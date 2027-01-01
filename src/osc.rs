//! Zero-dependency OSC 1.0 (Open Sound Control) UDP receiver.
//!
//! Runs a lightweight background UDP listener thread (only when enabled) that parses
//! incoming OSC messages & `#bundle` packets and forwards them over an `mpsc` channel
//! to the UI thread, waking `egui` immediately even while minimized to tray.
//! Never touches or allocates on the real-time audio thread.

use std::net::UdpSocket;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use eframe::egui;

pub const DEFAULT_OSC_PORT: u16 = 9000;

/// Supported OSC 1.0 argument types.
#[derive(Debug, Clone, PartialEq)]
pub enum OscArg {
    Float(f32),
    Int(i32),
    Bool(bool),
    String(String),
}

impl OscArg {
    #[inline]
    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            OscArg::Float(v) if v.is_finite() => Some(v),
            OscArg::Int(v) => Some(v as f32),
            OscArg::Bool(b) => Some(if b { 1.0 } else { 0.0 }),
            OscArg::String(ref s) => s.trim().parse::<f32>().ok().filter(|v| v.is_finite()),
            _ => None,
        }
    }

    #[inline]
    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            OscArg::Bool(b) => Some(b),
            OscArg::Int(v) => Some(v != 0),
            OscArg::Float(v) if v.is_finite() => Some(v >= 0.5),
            OscArg::String(ref s) => match s.trim().to_ascii_lowercase().as_str() {
                "1" | "true" | "on" | "yes" => Some(true),
                "0" | "false" | "off" | "no" => Some(false),
                _ => None,
            },
            _ => None,
        }
    }
}

/// A parsed OSC 1.0 message (`address` + typed arguments).
#[derive(Debug, Clone, PartialEq)]
pub struct OscMessage {
    pub addr: String,
    pub args: Vec<OscArg>,
}

impl OscMessage {
    #[inline]
    pub fn f32(&self, idx: usize) -> Option<f32> {
        self.args.get(idx).and_then(OscArg::as_f32)
    }

    #[inline]
    pub fn bool(&self, idx: usize) -> Option<bool> {
        self.args.get(idx).and_then(OscArg::as_bool)
    }

    /// True if this is a trigger / button press (no args, or first arg evaluates to true / > 0.5).
    #[inline]
    pub fn is_trigger(&self) -> bool {
        self.args.is_empty() || self.bool(0).unwrap_or(false)
    }

    /// Compact human-readable preview for the Settings UI live monitor.
    pub fn display_summary(&self) -> String {
        if self.args.is_empty() {
            return self.addr.clone();
        }
        let mut s = format!("{} ", self.addr);
        for (i, a) in self.args.iter().take(3).enumerate() {
            if i > 0 {
                s.push_str(", ");
            }
            match a {
                OscArg::Float(v) => s.push_str(&format!("{v:.2}")),
                OscArg::Int(v) => s.push_str(&format!("{v}")),
                OscArg::Bool(b) => s.push_str(if *b { "true" } else { "false" }),
                OscArg::String(t) => s.push_str(t),
            }
        }
        s
    }
}

/// Parse an OSC 1.0 UDP packet (single message or `#bundle`) into zero or more messages.
pub fn parse_osc_packet(buf: &[u8]) -> Vec<OscMessage> {
    let mut out = Vec::new();
    parse_osc_packet_into(buf, &mut out, 0);
    out
}

fn parse_osc_packet_into(buf: &[u8], out: &mut Vec<OscMessage>, depth: u8) {
    if buf.len() < 4 || depth > 8 {
        return;
    }
    if buf.starts_with(b"#bundle\0") {
        // #bundle\0 (8 bytes) + 8-byte timetag = 16 bytes header
        let mut pos = 16;
        while pos + 4 <= buf.len() {
            let elem_len = u32::from_be_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]])
                as usize;
            pos += 4;
            if elem_len == 0 || pos + elem_len > buf.len() {
                break;
            }
            parse_osc_packet_into(&buf[pos..pos + elem_len], out, depth + 1);
            pos += elem_len;
        }
        return;
    }

    if let Some(msg) = parse_osc_message(buf) {
        out.push(msg);
    }
}

fn read_osc_string(buf: &[u8], pos: &mut usize) -> Option<String> {
    if *pos >= buf.len() {
        return None;
    }
    let slice = &buf[*pos..];
    let nul = slice.iter().position(|&b| b == 0)?;
    let text = std::str::from_utf8(&slice[..nul]).ok()?.to_string();
    // Advance past null terminator and pad to 4-byte boundary
    let next = (*pos + nul + 4) & !3;
    *pos = next.min(buf.len());
    Some(text)
}

fn parse_osc_message(buf: &[u8]) -> Option<OscMessage> {
    let mut pos = 0;
    let addr = read_osc_string(buf, &mut pos)?;
    if !addr.starts_with('/') {
        return None;
    }

    let mut args = Vec::new();
    if pos < buf.len() && buf[pos] == b',' {
        let tags = read_osc_string(buf, &mut pos)?;
        for tag in tags.bytes().skip(1) {
            match tag {
                b'f' => {
                    if pos + 4 > buf.len() {
                        break;
                    }
                    let v = f32::from_be_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]]);
                    pos += 4;
                    args.push(OscArg::Float(v));
                }
                b'd' => {
                    if pos + 8 > buf.len() {
                        break;
                    }
                    let v = f64::from_be_bytes([
                        buf[pos],
                        buf[pos + 1],
                        buf[pos + 2],
                        buf[pos + 3],
                        buf[pos + 4],
                        buf[pos + 5],
                        buf[pos + 6],
                        buf[pos + 7],
                    ]);
                    pos += 8;
                    args.push(OscArg::Float(v as f32));
                }
                b'i' | b'r' => {
                    if pos + 4 > buf.len() {
                        break;
                    }
                    let v = i32::from_be_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]]);
                    pos += 4;
                    args.push(OscArg::Int(v));
                }
                b'h' => {
                    if pos + 8 > buf.len() {
                        break;
                    }
                    let v = i64::from_be_bytes([
                        buf[pos],
                        buf[pos + 1],
                        buf[pos + 2],
                        buf[pos + 3],
                        buf[pos + 4],
                        buf[pos + 5],
                        buf[pos + 6],
                        buf[pos + 7],
                    ]);
                    pos += 8;
                    args.push(OscArg::Int(v.clamp(i32::MIN as i64, i32::MAX as i64) as i32));
                }
                b's' | b'S' => {
                    if let Some(s) = read_osc_string(buf, &mut pos) {
                        args.push(OscArg::String(s));
                    } else {
                        break;
                    }
                }
                b'T' => args.push(OscArg::Bool(true)),
                b'F' => args.push(OscArg::Bool(false)),
                b'N' | b'I' => {}
                b'b' => {
                    // OSC blob: 4-byte length + padded payload (skip cleanly)
                    if pos + 4 > buf.len() {
                        break;
                    }
                    let blen = u32::from_be_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]])
                        as usize;
                    pos += 4;
                    let padded = (blen + 3) & !3;
                    if pos + padded > buf.len() {
                        break;
                    }
                    pos += padded;
                }
                _ => break,
            }
        }
    }

    Some(OscMessage { addr, args })
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OscStatus {
    Stopped,
    Listening(u16),
    Error(String),
}

/// Manages the optional background OSC UDP listener thread.
pub struct OscServer {
    stop_flag: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
    rx: Option<mpsc::Receiver<OscMessage>>,
    active_port: Option<u16>,
    pub status: OscStatus,
    pub rx_count: u64,
    pub last_summary: String,
}

impl OscServer {
    pub fn new() -> Self {
        Self {
            stop_flag: Arc::new(AtomicBool::new(false)),
            handle: None,
            rx: None,
            active_port: None,
            status: OscStatus::Stopped,
            rx_count: 0,
            last_summary: String::new(),
        }
    }

    /// Ensure the UDP listener matches `(enabled, port)`.
    pub fn sync(&mut self, enabled: bool, port: u16, ctx: Option<egui::Context>) {
        if !enabled {
            if self.handle.is_some() || self.status != OscStatus::Stopped {
                self.stop();
            }
            return;
        }

        if self.active_port == Some(port) && self.handle.is_some() {
            return;
        }

        self.stop();
        let bind_addr = format!("0.0.0.0:{port}");
        match UdpSocket::bind(&bind_addr) {
            Ok(sock) => {
                let _ = sock.set_read_timeout(Some(Duration::from_millis(120)));
                let stop_flag = Arc::new(AtomicBool::new(false));
                let stop_clone = Arc::clone(&stop_flag);
                let (tx, rx) = mpsc::channel::<OscMessage>();

                let handle = thread::Builder::new()
                    .name(format!("osc-udp-{port}"))
                    .spawn(move || {
                        let mut buf = [0u8; 4096];
                        while !stop_clone.load(Ordering::Relaxed) {
                            match sock.recv_from(&mut buf) {
                                Ok((n, _peer)) if n >= 4 => {
                                    let msgs = parse_osc_packet(&buf[..n]);
                                    if !msgs.is_empty() {
                                        for m in msgs {
                                            if tx.send(m).is_err() {
                                                return;
                                            }
                                        }
                                        if let Some(c) = ctx.as_ref() {
                                            c.request_repaint();
                                        }
                                    }
                                }
                                Ok(_) => {}
                                Err(ref e)
                                    if e.kind() == std::io::ErrorKind::WouldBlock
                                        || e.kind() == std::io::ErrorKind::TimedOut => {}
                                Err(_) => {
                                    thread::sleep(Duration::from_millis(50));
                                }
                            }
                        }
                    });

                match handle {
                    Ok(h) => {
                        self.stop_flag = stop_flag;
                        self.handle = Some(h);
                        self.rx = Some(rx);
                        self.active_port = Some(port);
                        self.status = OscStatus::Listening(port);
                    }
                    Err(e) => {
                        self.status = OscStatus::Error(format!("Thread error: {e}"));
                    }
                }
            }
            Err(e) => {
                self.status = OscStatus::Error(format!("UDP :{port} bind failed ({e})"));
            }
        }
    }

    pub fn stop(&mut self) {
        self.stop_flag.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        self.rx = None;
        self.active_port = None;
        self.status = OscStatus::Stopped;
    }

    /// Drain all pending OSC messages received since the last UI frame.
    pub fn poll_messages(&mut self) -> Vec<OscMessage> {
        let mut out = Vec::new();
        if let Some(rx) = self.rx.as_ref() {
            while let Ok(msg) = rx.try_recv() {
                self.rx_count = self.rx_count.saturating_add(1);
                self.last_summary = msg.display_summary();
                out.push(msg);
            }
        }
        out
    }
}

impl Drop for OscServer {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode_osc_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(s.as_bytes());
        out.push(0);
        while out.len() % 4 != 0 {
            out.push(0);
        }
    }

    #[test]
    fn parses_single_float_and_bool_osc_messages() {
        let mut pkt = Vec::new();
        encode_osc_str(&mut pkt, "/ambisonic/yaw");
        encode_osc_str(&mut pkt, ",f");
        pkt.extend_from_slice(&45.5_f32.to_be_bytes());

        let msgs = parse_osc_packet(&pkt);
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0].addr, "/ambisonic/yaw");
        assert!((msgs[0].f32(0).unwrap() - 45.5).abs() < 1e-5);

        let mut pkt2 = Vec::new();
        encode_osc_str(&mut pkt2, "/mic/mute");
        encode_osc_str(&mut pkt2, ",T");
        let msgs2 = parse_osc_packet(&pkt2);
        assert_eq!(msgs2.len(), 1);
        assert_eq!(msgs2[0].bool(0), Some(true));
    }

    #[test]
    fn parses_osc_bundle_with_multiple_messages() {
        let mut m1 = Vec::new();
        encode_osc_str(&mut m1, "/binaural/src_xy");
        encode_osc_str(&mut m1, ",ff");
        m1.extend_from_slice(&0.8_f32.to_be_bytes());
        m1.extend_from_slice(&(-0.4_f32).to_be_bytes());

        let mut m2 = Vec::new();
        encode_osc_str(&mut m2, "/deck/brake");
        encode_osc_str(&mut m2, ",i");
        m2.extend_from_slice(&1_i32.to_be_bytes());

        let mut bundle = Vec::new();
        bundle.extend_from_slice(b"#bundle\0");
        bundle.extend_from_slice(&[0u8; 8]); // immediate timetag
        bundle.extend_from_slice(&(m1.len() as u32).to_be_bytes());
        bundle.extend_from_slice(&m1);
        bundle.extend_from_slice(&(m2.len() as u32).to_be_bytes());
        bundle.extend_from_slice(&m2);

        let msgs = parse_osc_packet(&bundle);
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[0].addr, "/binaural/src_xy");
        assert!((msgs[0].f32(0).unwrap() - 0.8).abs() < 1e-5);
        assert!((msgs[0].f32(1).unwrap() + 0.4).abs() < 1e-5);
        assert_eq!(msgs[1].addr, "/deck/brake");
        assert!(msgs[1].is_trigger());
    }
}
