// SPDX-License-Identifier: GPL-3.0-or-later

//! The functional-Zorro-board boundary.
//!
//! A [`ZorroDevice`] is an expansion board that *does something* beyond
//! presenting RAM: it answers register reads/writes in its configured window,
//! advances on the colour clock, may assert an interrupt line, and may bus-
//! master DMA into Amiga memory. The in-tree A2091 SCSI controller and CDTV
//! DMAC implement it, and the WASM plugin host (`src/wasmboard.rs`) implements
//! it over a guest module so functional boards can be authored out of tree.
//!
//! [`DeviceHost`] is the narrow host-services view a device is handed on every
//! call. Today it exposes guest memory for DMA; capability hooks (CD audio,
//! networking) are added alongside the devices that need them. It also owns the
//! single DMA address decode (chip / slow / motherboard / accelerator /
//! Zorro-board RAM) that the A2091 and CDTV bus masters previously each
//! open-coded. Zorro II masters only drive the low 24 bits; a Zorro III master
//! like the A4091 reaches the 32-bit motherboard and accelerator banks too.

use crate::chipset::paula::{CdAudioRing, MhiAudioRing, ToccataAudioRing};
use crate::memory::{Memory, ACCEL_RAM_BASE, SLOW_RAM_BASE};

/// Read a big-endian word when both lanes select the same bank.
pub(crate) fn dma_read_word(mem: &Memory, addr: u32) -> Option<u16> {
    let word = dma_ram_bytes(mem, addr, 2)?;
    Some(u16::from_be_bytes([word[0], word[1]]))
}

pub(crate) fn dma_write_word(mem: &mut Memory, addr: u32, w: u16) -> bool {
    let Some(word) = dma_ram_bytes_mut(mem, addr, 2) else {
        return false;
    };
    word.copy_from_slice(&w.to_be_bytes());
    true
}

/// Which RAM bank a DMA range resolved to (see [`dma_ram_range`]).
#[derive(Clone, Copy)]
enum DmaBank {
    Chip,
    Slow,
    Motherboard,
    Accelerator,
    Zorro(usize),
}

/// The bank and offset holding the whole DMA range `[addr, addr + len)`, or
/// `None` when no single RAM bank holds all of it (it straddles two banks,
/// or touches unmapped space). All DMA access sizes share this decode.
///
/// Those accesses wrap at the top of the 32-bit address space, so a range
/// that runs past it is no single bank's either, even where a board's
/// window (one a guest configured at the very top) reaches beyond it. The
/// bounds are worked in `u64` so this also holds on 32-bit hosts.
fn dma_ram_range(mem: &Memory, addr: u32, len: usize) -> Option<(DmaBank, usize)> {
    let a = u64::from(addr);
    let end = a.checked_add(u64::try_from(len).ok()?)?;
    if end > 1 << 32 {
        return None;
    }
    if let Some((idx, off)) = mem.zorro.override_ram(addr, len) {
        return Some((DmaBank::Zorro(idx), off));
    }
    let fits = |base: u64, bank_len: usize| a >= base && end - base <= bank_len as u64;
    if fits(0, mem.chip_ram.len()) {
        return Some((DmaBank::Chip, a as usize));
    }
    if fits(SLOW_RAM_BASE, mem.slow_ram.len()) {
        return Some((DmaBank::Slow, (a - SLOW_RAM_BASE) as usize));
    }
    let mb = mem.mb_ram_base();
    if fits(mb, mem.mb_ram.len()) {
        return Some((DmaBank::Motherboard, (a - mb) as usize));
    }
    if fits(ACCEL_RAM_BASE, mem.accel_ram.len()) {
        return Some((DmaBank::Accelerator, (a - ACCEL_RAM_BASE) as usize));
    }
    mem.zorro
        .region_at(addr, len)
        .map(|(board, off)| (DmaBank::Zorro(board), off))
}

fn dma_ram_bytes(mem: &Memory, addr: u32, len: usize) -> Option<&[u8]> {
    let (bank, off) = dma_ram_range(mem, addr, len)?;
    let ram: &[u8] = match bank {
        DmaBank::Chip => &mem.chip_ram,
        DmaBank::Slow => &mem.slow_ram,
        DmaBank::Motherboard => &mem.mb_ram,
        DmaBank::Accelerator => &mem.accel_ram,
        DmaBank::Zorro(board) => mem.zorro.board_ram(board),
    };
    Some(&ram[off..off + len])
}

fn dma_ram_bytes_mut(mem: &mut Memory, addr: u32, len: usize) -> Option<&mut [u8]> {
    let (bank, off) = dma_ram_range(mem, addr, len)?;
    let ram: &mut [u8] = match bank {
        DmaBank::Chip => &mut mem.chip_ram,
        DmaBank::Slow => &mut mem.slow_ram,
        DmaBank::Motherboard => &mut mem.mb_ram,
        DmaBank::Accelerator => &mut mem.accel_ram,
        DmaBank::Zorro(board) => mem.zorro.board_ram_mut(board),
    };
    Some(&mut ram[off..off + len])
}

pub(crate) fn dma_read_byte(mem: &Memory, addr: u32) -> Option<u8> {
    Some(dma_ram_bytes(mem, addr, 1)?[0])
}

/// Writes all of `bytes` at `addr` if they lie wholly inside one RAM bank,
/// in one copy. `false` (nothing written) when the span is unmapped or
/// straddles banks; the caller then falls back to byte-wise writes.
pub(crate) fn dma_write_ram_span(mem: &mut Memory, addr: u32, bytes: &[u8]) -> bool {
    let Some(dst) = dma_ram_bytes_mut(mem, addr, bytes.len()) else {
        return false;
    };
    dst.copy_from_slice(bytes);
    true
}

pub(crate) fn dma_write_byte(mem: &mut Memory, addr: u32, b: u8) -> bool {
    let Some(byte) = dma_ram_bytes_mut(mem, addr, 1) else {
        return false;
    };
    byte[0] = b;
    true
}

/// When a timed device next changes, on its own, something the CPU or another
/// bus master can observe without accessing the device: an interrupt line it
/// drives, guest memory it writes by DMA, or a request for the bus.
///
/// Everything else a device does between accesses -- a status bit settling,
/// a counter advancing -- needs no deadline: every CPU access to a device
/// first brings it up to date, and a device tick is linear in the colour
/// clocks it is handed, so one long tick up to the deadline leaves the
/// device exactly where a run of short ticks would.
///
/// The CPU's event horizon (`Bus::cpu_event_horizon`) is the earliest of
/// these across every device. A halted CPU's `STOP` fast-forward naps to it,
/// and a `[cpu] jit` batch runs up to it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceDeadline {
    /// Nothing is scheduled: the device changes none of those until the CPU
    /// accesses it.
    Idle,
    /// The earliest such change is this many colour clocks from now (at
    /// least 1). It is a lower bound: nothing may happen before it, and it
    /// may pass with nothing happening.
    In(u32),
    /// The device cannot say: it has no deadline model, or what it does is
    /// driven by the host (a network frame, a plugin's own code). The
    /// horizon then treats it as due within a short fail-safe cap, and an
    /// optimisation that must be exact may not rely on the horizon at all.
    Unknown,
}

impl DeviceDeadline {
    /// A deadline from a device-internal "colour clocks until the next
    /// event, `None` when nothing is scheduled" answer.
    pub fn from_cck(cck: Option<u32>) -> Self {
        cck.map_or(Self::Idle, |cck| Self::In(cck.max(1)))
    }
}

/// Where the video beam is, for a board that keeps time by the field (the
/// Video Flyer's field clock). Only the bus's device tick knows it; a host
/// built for a CPU access carries none.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct HostBeam {
    /// The line the beam is on.
    pub vpos: u32,
    /// Long-frame flag of the field the beam is in (LOF).
    pub long_frame: bool,
    /// Emulated field counter: it steps when the beam wraps to line 0.
    pub frame: u64,
}

/// Which RAM bank a whole DMA span resolved to, plus the byte offset of
/// the span's first byte inside that bank's backing slice. Produced by
/// [`dma_span_region`], which owns the region order so the bulk read and
/// write paths cannot drift apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DmaRegion {
    Chip(usize),
    Slow(usize),
    Mb(usize),
    Accel(usize),
    Zorro { board: usize, off: usize },
}

/// Resolves `addr..addr + len` to a single RAM bank for the bulk DMA fast
/// path, or `None` when the span cannot be served by one slice copy and
/// the caller must fall back to the per-byte decode.
///
/// The decode order is exactly [`dma_read_byte`]/[`dma_write_byte`]'s --
/// chip, slow, motherboard, accelerator, then the Zorro board windows --
/// and this resolves the span's **first byte** through that order before
/// requiring the rest of the span to lie in the same bank. Resolving the
/// first byte first is what makes the fast path provably equivalent to the
/// per-byte loop: a span whose first byte is in one bank but which runs off
/// its end is declined here rather than silently re-resolved against a
/// later bank, because the per-byte loop would decode each of those trailing
/// bytes independently and they may legitimately land in a *different* bank,
/// or nowhere at all (reading `0xFF`, dropping on write).
///
/// `None` is likewise returned for an empty span (the callers' no-op) and
/// for one that would wrap past `0xFFFF_FFFF`, since the per-byte
/// `addr.wrapping_add(i)` sends the wrapped tail back to low addresses that
/// no single slice covers.
fn dma_span_region(mem: &Memory, addr: u32, len: usize) -> Option<DmaRegion> {
    if len == 0 {
        return None;
    }
    let a = addr as u64;
    let end = a + len as u64; // exclusive
    if end > u64::from(u32::MAX) + 1 {
        return None;
    }

    // A board asserting /OVR owns its window ahead of every other bank, as
    // in `dma_ram_range`. Resolved on the first byte, like the rest.
    if mem.zorro.override_ram(addr, 1).is_some() {
        return mem
            .zorro
            .override_ram(addr, len)
            .map(|(board, off)| DmaRegion::Zorro { board, off });
    }

    let chip = mem.chip_ram.len() as u64;
    if a < chip {
        return (end <= chip).then_some(DmaRegion::Chip(a as usize));
    }
    let slow = SLOW_RAM_BASE;
    if a >= slow && a < slow + mem.slow_ram.len() as u64 {
        return (end <= slow + mem.slow_ram.len() as u64)
            .then_some(DmaRegion::Slow((a - slow) as usize));
    }
    let mb = mem.mb_ram_base();
    if a >= mb && a < mb + mem.mb_ram.len() as u64 {
        return (end <= mb + mem.mb_ram.len() as u64).then_some(DmaRegion::Mb((a - mb) as usize));
    }
    let accel = ACCEL_RAM_BASE;
    if a >= accel && a < accel + mem.accel_ram.len() as u64 {
        return (end <= accel + mem.accel_ram.len() as u64)
            .then_some(DmaRegion::Accel((a - accel) as usize));
    }

    // Zorro board windows. `region_at` already takes a size and only
    // matches a window the whole span fits inside, but it returns the
    // first window that fits *at that size* -- which, if windows ever
    // overlapped, could be a later window than the one the first byte
    // alone resolves to. Requiring both queries to name the same board
    // keeps the first-byte rule above intact.
    let (first_board, _) = mem.zorro.region_at(addr, 1)?;
    let (board, off) = mem.zorro.region_at(addr, len)?;
    (board == first_board).then_some(DmaRegion::Zorro { board, off })
}

/// One board's queued write into a guest address, destined for another
/// device-backed board's window (or, rarely, ordinary RAM, which the
/// board could have written directly but chose to route through the same
/// queue anyway) -- see [`ZorroDevice::take_pending_dma_writes`].
#[derive(Debug, Clone)]
pub struct PendingDmaWrite {
    /// The guest address the bytes are destined for.
    pub addr: u32,
    pub bytes: Vec<u8>,
}

/// The host-services view handed to a [`ZorroDevice`] on every call. Wraps the
/// guest [`Memory`] so a board can DMA, and is the place capability hooks are
/// added (CD audio injection, networking) as the boards that need them land.
pub struct DeviceHost<'a> {
    mem: &'a mut Memory,
    /// Paula's CD-audio ring, available only on a host built for the CDTV tick.
    cd_audio: Option<&'a mut CdAudioRing>,
    /// Paula's Toccata-board audio ring, available only on the bus's
    /// generic Zorro-board tick host (see `for_slot_with_audio`).
    toccata_audio: Option<&'a mut ToccataAudioRing>,
    /// Paula's MHI-board audio ring, available only on the bus's generic
    /// Zorro-board tick host (see `for_slot_with_audio`).
    mhi_audio: Option<&'a mut MhiAudioRing>,
    /// The device slot this host was built for, so a bus-mastering board
    /// can recognize DMA addresses inside its own configured window (the
    /// A4091 self-test DMAs its own registers) without re-entering itself.
    self_slot: Option<usize>,
    /// Whether the device reached into guest memory through this host. The
    /// CPU bus checks this after a device access and invalidates its data
    /// cache: host-side writes land behind the CPU's cache model, so a
    /// cached line over DMA'd RAM would otherwise read back stale.
    touched_memory: bool,
    /// Whether the device actually WROTE guest memory through this host's
    /// DMA write helpers (`dma_write_word`/`dma_write`, or a board's own
    /// free-function write path reported via `note_wrote_memory`). Unlike
    /// `touched_memory` -- which `memory_mut` sets on ANY access, reads
    /// included -- this only latches on real writes, so the bus tick loop
    /// can drop the CPU's data-cache model exactly when DMA landed instead
    /// of on every tick of a board that merely borrows memory (the A2091
    /// ticks `memory_mut` unconditionally; latching on that would disable
    /// the data cache outright on such machines).
    wrote_memory: bool,
    /// The beam position, on the bus's device tick (see [`HostBeam`]).
    beam: Option<HostBeam>,
}

impl<'a> DeviceHost<'a> {
    pub fn new(mem: &'a mut Memory) -> Self {
        Self {
            mem,
            cd_audio: None,
            toccata_audio: None,
            mhi_audio: None,
            self_slot: None,
            touched_memory: false,
            wrote_memory: false,
            beam: None,
        }
    }

    /// A host view that knows which device slot it serves. See `self_slot`.
    pub fn for_slot(mem: &'a mut Memory, slot: usize) -> Self {
        Self {
            mem,
            cd_audio: None,
            toccata_audio: None,
            mhi_audio: None,
            self_slot: Some(slot),
            touched_memory: false,
            wrote_memory: false,
            beam: None,
        }
    }

    /// The window offset when `addr` falls inside the calling device's own
    /// configured board window, `None` otherwise (or when the host was not
    /// built with a slot).
    pub fn own_window_offset(&self, addr: u32) -> Option<u32> {
        let slot = self.self_slot?;
        match self.mem.zorro.device_region_at(addr, 1) {
            Some((crate::zorro::BoardBacking::Device(s), off)) if s == slot => Some(off),
            _ => None,
        }
    }

    /// A host view that also exposes Paula's CD-audio ring, for the CDTV DMAC
    /// tick (which streams CD audio rather than touching guest memory).
    pub fn with_cd_audio(mem: &'a mut Memory, cd_audio: &'a mut CdAudioRing) -> Self {
        Self {
            mem,
            cd_audio: Some(cd_audio),
            toccata_audio: None,
            mhi_audio: None,
            self_slot: None,
            touched_memory: false,
            wrote_memory: false,
            beam: None,
        }
    }

    /// A slot-aware host that also exposes Paula's CD-audio, Toccata, and
    /// MHI rings: the bus's generic Zorro-board tick loop, where a SCSI
    /// board's CD-ROM target streams CD-DA and a fitted Toccata/MHI streams
    /// its own resampled output. Each ring is `None` for a run without that
    /// hardware; a board that never asks for a ring it wasn't given never
    /// notices the difference.
    pub fn for_slot_with_audio(
        mem: &'a mut Memory,
        slot: usize,
        cd_audio: &'a mut CdAudioRing,
        toccata_audio: &'a mut ToccataAudioRing,
        mhi_audio: &'a mut MhiAudioRing,
    ) -> Self {
        Self {
            mem,
            cd_audio: Some(cd_audio),
            toccata_audio: Some(toccata_audio),
            mhi_audio: Some(mhi_audio),
            self_slot: Some(slot),
            touched_memory: false,
            wrote_memory: false,
            beam: None,
        }
    }

    /// The same host, carrying the beam position (the bus's device tick).
    pub fn with_beam(mut self, beam: HostBeam) -> Self {
        self.beam = Some(beam);
        self
    }

    /// Where the beam is, when the host was built with it.
    pub fn beam(&self) -> Option<HostBeam> {
        self.beam
    }

    /// The guest memory the board DMAs into.
    pub fn memory_mut(&mut self) -> &mut Memory {
        self.touched_memory = true;
        self.mem
    }

    /// Whether the device reached into guest memory through this host (see
    /// `touched_memory`). Read by the CPU bus after an access to decide if
    /// its data cache must be invalidated.
    pub fn touched_memory(&self) -> bool {
        self.touched_memory
    }

    /// Whether the device actually wrote guest memory through this host
    /// (see `wrote_memory`). The bus tick loop drains this into
    /// `Bus::devices_wrote_memory` so tick-path DMA drops the CPU's
    /// modelled data cache.
    pub fn wrote_memory(&self) -> bool {
        self.wrote_memory
    }

    /// Report a guest-memory write performed outside this host's own DMA
    /// helpers (a board pumping DMA through the free `dma_write_*`
    /// functions against `memory_mut`, like the A2091/CDTV).
    pub fn note_wrote_memory(&mut self) {
        self.wrote_memory = true;
    }

    /// Paula's CD-audio ring. Only present on a host built via
    /// [`DeviceHost::with_cd_audio`] (the CDTV tick path); requesting it
    /// elsewhere is a wiring bug.
    pub fn cd_audio(&mut self) -> &mut CdAudioRing {
        self.cd_audio
            .as_deref_mut()
            .expect("DeviceHost::cd_audio requested without a CD-audio ring")
    }

    /// Paula's CD-audio ring when this host carries one. The bus tick loop
    /// provides it; hosts built for memory-access dispatch do not.
    pub fn cd_audio_opt(&mut self) -> Option<&mut CdAudioRing> {
        self.cd_audio.as_deref_mut()
    }

    /// Paula's Toccata-audio ring. Only present on a host built via
    /// [`DeviceHost::for_slot_with_audio`] (the bus tick loop); requesting
    /// it elsewhere is a wiring bug.
    pub fn toccata_audio(&mut self) -> &mut ToccataAudioRing {
        self.toccata_audio
            .as_deref_mut()
            .expect("DeviceHost::toccata_audio requested without a Toccata-audio ring")
    }

    /// Paula's MHI-audio ring. Only present on a host built via
    /// [`DeviceHost::for_slot_with_audio`] (the bus tick loop); requesting
    /// it elsewhere is a wiring bug.
    pub fn mhi_audio(&mut self) -> &mut MhiAudioRing {
        self.mhi_audio
            .as_deref_mut()
            .expect("DeviceHost::mhi_audio requested without an MHI-audio ring")
    }

    // These wrap the shared decode for boards that hold a `DeviceHost` rather
    // than a bare `&Memory`. The in-tree A2091/CDTV call the free functions
    // directly; the WASM plugin host routes its DMA imports here.
    /// 24-bit DMA word read; `None` when the address is unmapped.
    pub fn dma_read_word(&self, addr: u32) -> Option<u16> {
        dma_read_word(self.mem, addr)
    }

    /// 24-bit DMA word write; `false` when the target is unmapped.
    pub fn dma_write_word(&mut self, addr: u32, w: u16) -> bool {
        self.touched_memory = true;
        self.wrote_memory = true;
        dma_write_word(self.mem, addr, w)
    }

    /// 24-bit DMA byte read; `None` when the address is unmapped.
    pub fn dma_read_byte(&self, addr: u32) -> Option<u8> {
        dma_read_byte(self.mem, addr)
    }

    /// The guest RAM behind the whole range `[addr, addr + len)`, when one
    /// RAM bank (chip, slow, motherboard, accelerator, or a Zorro board's)
    /// holds all of it; `None` otherwise. Lets a bus master move a buffer in
    /// one copy, with word or byte accesses left for a range that straddles
    /// banks or touches unmapped space.
    pub fn dma_ram(&self, addr: u32, len: usize) -> Option<&[u8]> {
        dma_ram_bytes(self.mem, addr, len)
    }

    /// Writable [`Self::dma_ram`]. A range that resolves counts as a DMA
    /// write for the CPU data-cache invalidation (`wrote_memory`).
    pub fn dma_ram_mut(&mut self, addr: u32, len: usize) -> Option<&mut [u8]> {
        let data = dma_ram_bytes_mut(self.mem, addr, len)?;
        self.touched_memory = true;
        self.wrote_memory = true;
        Some(data)
    }

    /// Bulk DMA read into `buf` starting at Amiga `addr` (byte-granular 24-bit
    /// decode; unmapped bytes read as 0xFF). The WASM plugin host's `dma_read`
    /// import routes here.
    pub fn dma_read(&self, addr: u32, buf: &mut [u8]) {
        // Fast path: one region decode for the whole span, then one slice
        // copy. A transfer that does not lie wholly inside a single bank
        // (or is empty, or wraps) falls through to the per-byte decode
        // below, which stays the definition of what this does -- see
        // `dma_span_region`.
        if let Some(region) = dma_span_region(self.mem, addr, buf.len()) {
            let n = buf.len();
            let src = match region {
                DmaRegion::Chip(o) => self.mem.chip_ram.get(o..o + n),
                DmaRegion::Slow(o) => self.mem.slow_ram.get(o..o + n),
                DmaRegion::Mb(o) => self.mem.mb_ram.get(o..o + n),
                DmaRegion::Accel(o) => self.mem.accel_ram.get(o..o + n),
                DmaRegion::Zorro { board, off } => {
                    self.mem.zorro.board_ram(board).get(off..off + n)
                }
            };
            if let Some(src) = src {
                buf.copy_from_slice(src);
                return;
            }
        }
        for (i, b) in buf.iter_mut().enumerate() {
            *b = dma_read_byte(self.mem, addr.wrapping_add(i as u32)).unwrap_or(0xFF);
        }
    }

    /// Bulk DMA write of `buf` to Amiga `addr` (byte-granular 24-bit decode;
    /// unmapped bytes dropped). The WASM plugin host's `dma_write` import
    /// routes here.
    pub fn dma_write(&mut self, addr: u32, buf: &[u8]) {
        // Set unconditionally, before any early return: these report that
        // the board reached for guest memory at all, not that a byte
        // landed, and an entirely unmapped write still counts (the CPU
        // bus's cache invalidation depends on it).
        self.touched_memory = true;
        self.wrote_memory = true;
        // Fast path: see `DeviceHost::dma_read`.
        if let Some(region) = dma_span_region(self.mem, addr, buf.len()) {
            let n = buf.len();
            let dst = match region {
                DmaRegion::Chip(o) => self.mem.chip_ram.get_mut(o..o + n),
                DmaRegion::Slow(o) => self.mem.slow_ram.get_mut(o..o + n),
                DmaRegion::Mb(o) => self.mem.mb_ram.get_mut(o..o + n),
                DmaRegion::Accel(o) => self.mem.accel_ram.get_mut(o..o + n),
                DmaRegion::Zorro { board, off } => {
                    self.mem.zorro.board_ram_mut(board).get_mut(off..off + n)
                }
            };
            if let Some(dst) = dst {
                dst.copy_from_slice(buf);
                return;
            }
        }
        for (i, b) in buf.iter().enumerate() {
            dma_write_byte(self.mem, addr.wrapping_add(i as u32), *b);
        }
    }
}

/// A functional Zorro expansion board.
///
/// Implementors handle register access in their configured window
/// (`read`/`write`, offset-relative), advance on the colour clock (`tick`), and
/// expose level-sensitive interrupt lines the bus polls. DMA goes through the
/// [`DeviceHost`]; the bus owns interrupt latching and recognition latency, so a
/// device only reports its line state and never pulses INTREQ.
pub trait ZorroDevice {
    /// Read `size` bytes at window offset `off`.
    fn read(&mut self, off: u32, size: usize, host: &mut DeviceHost) -> u32;

    /// Write `size` bytes of `value` at window offset `off`.
    fn write(&mut self, off: u32, size: usize, value: u32, host: &mut DeviceHost);

    /// Side-effect-free debugger peek of the word at window offset `off`:
    /// what a read would return where that is knowable without disturbing
    /// device state (e.g. boot ROM), None elsewhere (live registers).
    fn peek_word(&self, off: u32) -> Option<u16> {
        let _ = off;
        None
    }

    /// The board's boot ROM as (window offset, bytes), when the CPU may read
    /// it as plain memory: reads there have no side effects and observe no
    /// device state, and the bytes change only through a guest write to the
    /// window. The batch CPU path (`[cpu] jit`) maps such a ROM directly,
    /// the way it maps Kickstart, so a driver that executes in place from
    /// the board window stops paying a device access for every opcode word.
    /// `None` (the default) keeps every access on the device path.
    ///
    /// The bytes must stay at one address for as long as the board exists.
    /// The batch path hands the core that address and the core keeps it
    /// until its batch returns, and a batch can hold the access that makes
    /// the board reset or rebuild itself. A board that renews its ROM
    /// writes the new bytes into the same storage; it never swaps the
    /// storage for another.
    fn plain_rom(&self) -> Option<(u32, &[u8])> {
        None
    }

    /// Advance the device by the elapsed `cck` colour clocks. The bus calls
    /// every installed board at each timed-device boundary, then samples its
    /// interrupt lines. Boards own their internal idle fast paths.
    fn tick(&mut self, cck: u32, host: &mut DeviceHost);

    /// When the board next asserts an interrupt line, writes guest memory or
    /// requests the bus on its own (see [`DeviceDeadline`]). The default is
    /// [`DeviceDeadline::Unknown`]: a board that declares no deadline fails
    /// safe, bounding the CPU's event horizon instead of being taken as idle.
    fn next_deadline(&self) -> DeviceDeadline {
        DeviceDeadline::Unknown
    }

    /// Whether the board is feeding host audio (a CD drive playing CD-DA,
    /// a sound card playing) into one of Paula's mixer rings. Its tick
    /// fills the ring before Paula drains it for the same span, so how the
    /// time is cut into ticks changes what the mixer plays; the wait-loop
    /// skip, which batches device time, waits while a board streams. A
    /// board that streams audio must say so.
    fn streams_audio(&self) -> bool {
        false
    }

    /// INT2 (PORTS) line state. Level-sensitive: held true while asserted.
    fn int2_line(&self) -> bool {
        false
    }

    /// INT6 (EXTER) line state. Level-sensitive: held true while asserted.
    fn int6_line(&self) -> bool {
        false
    }

    /// Drain and report board activity for the HDD/status LED.
    fn take_activity(&mut self) -> bool {
        false
    }

    /// Bytes this board queued for a guest address during this tick or
    /// the doorbell/register write that preceded it, drained by the bus
    /// once every board has ticked (`Bus`'s "Cross-board DMA" pass, right
    /// after the "Functional Zorro-chain boards" tick loop). A board
    /// cannot simply reach into a sibling board's window from inside its
    /// own `write`/`tick`: that would need this board's own `&mut self`
    /// call to also mutably borrow another element of the same
    /// `Bus::devices` vector at the same time, which Rust's aliasing
    /// rules refuse (there is no `own_window_offset`-style trick for
    /// *another* board's window the way there is for a board's own). The
    /// bus, which is not inside any single board's borrow at the point it
    /// drains this, can freely index a second board and apply the write
    /// there through the ordinary [`ZorroDevice::write`] path -- from the
    /// target board's point of view this is indistinguishable from an
    /// register access, exactly as a real DMA write would be.
    ///
    /// The target address may resolve to ordinary RAM, another
    /// device-backed board, or nothing at all; the bus resolves it the
    /// same way any other bus master's DMA is resolved
    /// ([`dma_write_byte`] for RAM, [`ZorroChain::device_region_at`] for
    /// a device). A board that never needs this (almost all of them)
    /// need not override it; the default is the empty queue.
    fn take_pending_dma_writes(&mut self) -> Vec<PendingDmaWrite> {
        Vec::new()
    }

    /// Return the board to its power-on state (keeps attached media/ROM).
    fn reset(&mut self);

    /// A stable identifier for logging and snapshot matching.
    fn kind(&self) -> &'static str;
}

mod builtin_rom;
mod state;
pub use builtin_rom::BuiltinRom;
pub use state::BoardDevice;

impl ZorroDevice for BoardDevice {
    fn read(&mut self, off: u32, size: usize, host: &mut DeviceHost) -> u32 {
        match self {
            BoardDevice::A2091(d) => ZorroDevice::read(d, off, size, host),
            BoardDevice::A4091(d) => ZorroDevice::read(d, off, size, host),
            BoardDevice::A2065(d) => ZorroDevice::read(d, off, size, host),
            #[cfg(feature = "wasm-boards")]
            BoardDevice::Wasm(d) => ZorroDevice::read(d, off, size, host),
            BoardDevice::Filesys(d) => ZorroDevice::read(d, off, size, host),
            BoardDevice::Z3660(d) => ZorroDevice::read(d, off, size, host),
            BoardDevice::Picasso2(d) => ZorroDevice::read(d.as_mut(), off, size, host),
            BoardDevice::IdeZorro(d) => ZorroDevice::read(d, off, size, host),
            BoardDevice::GraffityZ2(d) => ZorroDevice::read(d.as_mut(), off, size, host),
            BoardDevice::GraffityZ3(d) => ZorroDevice::read(d.as_mut(), off, size, host),
            BoardDevice::Toccata(d) => ZorroDevice::read(d.as_mut(), off, size, host),
            #[cfg(feature = "mhi")]
            BoardDevice::Mhi(d) => ZorroDevice::read(d.as_mut(), off, size, host),
            #[cfg(feature = "cd32-fmv")]
            BoardDevice::Cd32Fmv(d) => ZorroDevice::read(d.as_mut(), off, size, host),
            BoardDevice::Copperhf(d) => ZorroDevice::read(d, off, size, host),
            BoardDevice::Sf2000Sd(d) => ZorroDevice::read(d, off, size, host),
            #[cfg(feature = "c3d")]
            BoardDevice::C3d(d) => ZorroDevice::read(d.as_mut(), off, size, host),
            BoardDevice::Flyer(d) => ZorroDevice::read(d.as_mut(), off, size, host),
        }
    }

    fn write(&mut self, off: u32, size: usize, value: u32, host: &mut DeviceHost) {
        match self {
            BoardDevice::A2091(d) => ZorroDevice::write(d, off, size, value, host),
            BoardDevice::A4091(d) => ZorroDevice::write(d, off, size, value, host),
            BoardDevice::A2065(d) => ZorroDevice::write(d, off, size, value, host),
            #[cfg(feature = "wasm-boards")]
            BoardDevice::Wasm(d) => ZorroDevice::write(d, off, size, value, host),
            BoardDevice::Filesys(d) => ZorroDevice::write(d, off, size, value, host),
            BoardDevice::Z3660(d) => ZorroDevice::write(d, off, size, value, host),
            BoardDevice::Picasso2(d) => ZorroDevice::write(d.as_mut(), off, size, value, host),
            BoardDevice::IdeZorro(d) => ZorroDevice::write(d, off, size, value, host),
            BoardDevice::GraffityZ2(d) => ZorroDevice::write(d.as_mut(), off, size, value, host),
            BoardDevice::GraffityZ3(d) => ZorroDevice::write(d.as_mut(), off, size, value, host),
            BoardDevice::Toccata(d) => ZorroDevice::write(d.as_mut(), off, size, value, host),
            #[cfg(feature = "mhi")]
            BoardDevice::Mhi(d) => ZorroDevice::write(d.as_mut(), off, size, value, host),
            #[cfg(feature = "cd32-fmv")]
            BoardDevice::Cd32Fmv(d) => ZorroDevice::write(d.as_mut(), off, size, value, host),
            BoardDevice::Copperhf(d) => ZorroDevice::write(d, off, size, value, host),
            BoardDevice::Sf2000Sd(d) => ZorroDevice::write(d, off, size, value, host),
            #[cfg(feature = "c3d")]
            BoardDevice::C3d(d) => ZorroDevice::write(d.as_mut(), off, size, value, host),
            BoardDevice::Flyer(d) => ZorroDevice::write(d.as_mut(), off, size, value, host),
        }
    }

    fn plain_rom(&self) -> Option<(u32, &[u8])> {
        match self {
            BoardDevice::Filesys(d) => ZorroDevice::plain_rom(d),
            BoardDevice::Copperhf(d) => ZorroDevice::plain_rom(d),
            _ => None,
        }
    }

    fn peek_word(&self, off: u32) -> Option<u16> {
        match self {
            BoardDevice::A2091(d) => ZorroDevice::peek_word(d, off),
            BoardDevice::A4091(d) => ZorroDevice::peek_word(d, off),
            BoardDevice::A2065(d) => ZorroDevice::peek_word(d, off),
            #[cfg(feature = "wasm-boards")]
            BoardDevice::Wasm(d) => ZorroDevice::peek_word(d, off),
            BoardDevice::Filesys(d) => ZorroDevice::peek_word(d, off),
            BoardDevice::Z3660(d) => ZorroDevice::peek_word(d, off),
            BoardDevice::Picasso2(d) => ZorroDevice::peek_word(d.as_ref(), off),
            BoardDevice::IdeZorro(d) => ZorroDevice::peek_word(d, off),
            BoardDevice::GraffityZ2(d) => ZorroDevice::peek_word(d.as_ref(), off),
            BoardDevice::GraffityZ3(d) => ZorroDevice::peek_word(d.as_ref(), off),
            BoardDevice::Toccata(d) => ZorroDevice::peek_word(d.as_ref(), off),
            #[cfg(feature = "mhi")]
            BoardDevice::Mhi(d) => ZorroDevice::peek_word(d.as_ref(), off),
            #[cfg(feature = "cd32-fmv")]
            BoardDevice::Cd32Fmv(d) => ZorroDevice::peek_word(d.as_ref(), off),
            BoardDevice::Copperhf(d) => ZorroDevice::peek_word(d, off),
            BoardDevice::Sf2000Sd(d) => ZorroDevice::peek_word(d, off),
            #[cfg(feature = "c3d")]
            BoardDevice::C3d(d) => ZorroDevice::peek_word(d.as_ref(), off),
            BoardDevice::Flyer(d) => ZorroDevice::peek_word(d.as_ref(), off),
        }
    }

    fn tick(&mut self, cck: u32, host: &mut DeviceHost) {
        match self {
            BoardDevice::A2091(d) => ZorroDevice::tick(d, cck, host),
            BoardDevice::A4091(d) => ZorroDevice::tick(d, cck, host),
            BoardDevice::A2065(d) => ZorroDevice::tick(d, cck, host),
            #[cfg(feature = "wasm-boards")]
            BoardDevice::Wasm(d) => ZorroDevice::tick(d, cck, host),
            BoardDevice::Filesys(d) => ZorroDevice::tick(d, cck, host),
            BoardDevice::Z3660(d) => ZorroDevice::tick(d, cck, host),
            BoardDevice::Picasso2(d) => ZorroDevice::tick(d.as_mut(), cck, host),
            BoardDevice::IdeZorro(d) => ZorroDevice::tick(d, cck, host),
            BoardDevice::GraffityZ2(d) => ZorroDevice::tick(d.as_mut(), cck, host),
            BoardDevice::GraffityZ3(d) => ZorroDevice::tick(d.as_mut(), cck, host),
            BoardDevice::Toccata(d) => ZorroDevice::tick(d.as_mut(), cck, host),
            #[cfg(feature = "mhi")]
            BoardDevice::Mhi(d) => ZorroDevice::tick(d.as_mut(), cck, host),
            #[cfg(feature = "cd32-fmv")]
            BoardDevice::Cd32Fmv(d) => ZorroDevice::tick(d.as_mut(), cck, host),
            BoardDevice::Copperhf(d) => ZorroDevice::tick(d, cck, host),
            BoardDevice::Sf2000Sd(d) => ZorroDevice::tick(d, cck, host),
            #[cfg(feature = "c3d")]
            BoardDevice::C3d(d) => ZorroDevice::tick(d.as_mut(), cck, host),
            BoardDevice::Flyer(d) => ZorroDevice::tick(d.as_mut(), cck, host),
        }
    }

    fn next_deadline(&self) -> DeviceDeadline {
        match self {
            BoardDevice::A2091(d) => ZorroDevice::next_deadline(d),
            BoardDevice::A4091(d) => ZorroDevice::next_deadline(d),
            BoardDevice::A2065(d) => ZorroDevice::next_deadline(d),
            #[cfg(feature = "wasm-boards")]
            BoardDevice::Wasm(d) => ZorroDevice::next_deadline(d),
            BoardDevice::Filesys(d) => ZorroDevice::next_deadline(d),
            BoardDevice::Z3660(d) => ZorroDevice::next_deadline(d),
            BoardDevice::Picasso2(d) => ZorroDevice::next_deadline(d.as_ref()),
            BoardDevice::IdeZorro(d) => ZorroDevice::next_deadline(d),
            BoardDevice::GraffityZ2(d) => ZorroDevice::next_deadline(d.as_ref()),
            BoardDevice::GraffityZ3(d) => ZorroDevice::next_deadline(d.as_ref()),
            BoardDevice::Toccata(d) => ZorroDevice::next_deadline(d.as_ref()),
            #[cfg(feature = "mhi")]
            BoardDevice::Mhi(d) => ZorroDevice::next_deadline(d.as_ref()),
            #[cfg(feature = "cd32-fmv")]
            BoardDevice::Cd32Fmv(d) => ZorroDevice::next_deadline(d.as_ref()),
            BoardDevice::Copperhf(d) => ZorroDevice::next_deadline(d),
            BoardDevice::Sf2000Sd(d) => ZorroDevice::next_deadline(d),
            #[cfg(feature = "c3d")]
            BoardDevice::C3d(d) => ZorroDevice::next_deadline(d.as_ref()),
            BoardDevice::Flyer(d) => ZorroDevice::next_deadline(d.as_ref()),
        }
    }

    fn streams_audio(&self) -> bool {
        match self {
            BoardDevice::A2091(d) => ZorroDevice::streams_audio(d),
            BoardDevice::A4091(d) => ZorroDevice::streams_audio(d),
            BoardDevice::IdeZorro(d) => ZorroDevice::streams_audio(d),
            BoardDevice::Toccata(d) => ZorroDevice::streams_audio(d.as_ref()),
            #[cfg(feature = "mhi")]
            BoardDevice::Mhi(d) => ZorroDevice::streams_audio(d.as_ref()),
            #[cfg(feature = "cd32-fmv")]
            BoardDevice::Cd32Fmv(d) => ZorroDevice::streams_audio(d.as_ref()),
            #[cfg(feature = "wasm-boards")]
            BoardDevice::Wasm(d) => ZorroDevice::streams_audio(d),
            _ => false,
        }
    }

    fn int2_line(&self) -> bool {
        match self {
            BoardDevice::A2091(d) => ZorroDevice::int2_line(d),
            BoardDevice::A4091(d) => ZorroDevice::int2_line(d),
            BoardDevice::A2065(d) => ZorroDevice::int2_line(d),
            #[cfg(feature = "wasm-boards")]
            BoardDevice::Wasm(d) => ZorroDevice::int2_line(d),
            BoardDevice::Filesys(d) => ZorroDevice::int2_line(d),
            BoardDevice::Z3660(d) => ZorroDevice::int2_line(d),
            BoardDevice::Picasso2(d) => ZorroDevice::int2_line(d.as_ref()),
            BoardDevice::IdeZorro(d) => ZorroDevice::int2_line(d),
            BoardDevice::GraffityZ2(d) => ZorroDevice::int2_line(d.as_ref()),
            BoardDevice::GraffityZ3(d) => ZorroDevice::int2_line(d.as_ref()),
            BoardDevice::Toccata(d) => ZorroDevice::int2_line(d.as_ref()),
            #[cfg(feature = "mhi")]
            BoardDevice::Mhi(d) => ZorroDevice::int2_line(d.as_ref()),
            #[cfg(feature = "cd32-fmv")]
            BoardDevice::Cd32Fmv(d) => ZorroDevice::int2_line(d.as_ref()),
            BoardDevice::Copperhf(d) => ZorroDevice::int2_line(d),
            BoardDevice::Sf2000Sd(d) => ZorroDevice::int2_line(d),
            #[cfg(feature = "c3d")]
            BoardDevice::C3d(d) => ZorroDevice::int2_line(d.as_ref()),
            BoardDevice::Flyer(d) => ZorroDevice::int2_line(d.as_ref()),
        }
    }

    fn int6_line(&self) -> bool {
        match self {
            BoardDevice::A2091(d) => ZorroDevice::int6_line(d),
            BoardDevice::A4091(d) => ZorroDevice::int6_line(d),
            BoardDevice::A2065(d) => ZorroDevice::int6_line(d),
            #[cfg(feature = "wasm-boards")]
            BoardDevice::Wasm(d) => ZorroDevice::int6_line(d),
            BoardDevice::Filesys(d) => ZorroDevice::int6_line(d),
            BoardDevice::Z3660(d) => ZorroDevice::int6_line(d),
            BoardDevice::Picasso2(d) => ZorroDevice::int6_line(d.as_ref()),
            BoardDevice::IdeZorro(d) => ZorroDevice::int6_line(d),
            BoardDevice::GraffityZ2(d) => ZorroDevice::int6_line(d.as_ref()),
            BoardDevice::GraffityZ3(d) => ZorroDevice::int6_line(d.as_ref()),
            BoardDevice::Toccata(d) => ZorroDevice::int6_line(d.as_ref()),
            #[cfg(feature = "mhi")]
            BoardDevice::Mhi(d) => ZorroDevice::int6_line(d.as_ref()),
            #[cfg(feature = "cd32-fmv")]
            BoardDevice::Cd32Fmv(d) => ZorroDevice::int6_line(d.as_ref()),
            BoardDevice::Copperhf(d) => ZorroDevice::int6_line(d),
            BoardDevice::Sf2000Sd(d) => ZorroDevice::int6_line(d),
            #[cfg(feature = "c3d")]
            BoardDevice::C3d(d) => ZorroDevice::int6_line(d.as_ref()),
            BoardDevice::Flyer(d) => ZorroDevice::int6_line(d.as_ref()),
        }
    }

    fn take_activity(&mut self) -> bool {
        match self {
            BoardDevice::A2091(d) => ZorroDevice::take_activity(d),
            BoardDevice::A4091(d) => ZorroDevice::take_activity(d),
            BoardDevice::A2065(d) => ZorroDevice::take_activity(d),
            #[cfg(feature = "wasm-boards")]
            BoardDevice::Wasm(d) => ZorroDevice::take_activity(d),
            BoardDevice::Filesys(d) => ZorroDevice::take_activity(d),
            BoardDevice::Z3660(d) => ZorroDevice::take_activity(d),
            BoardDevice::Picasso2(d) => ZorroDevice::take_activity(d.as_mut()),
            BoardDevice::IdeZorro(d) => ZorroDevice::take_activity(d),
            BoardDevice::GraffityZ2(d) => ZorroDevice::take_activity(d.as_mut()),
            BoardDevice::GraffityZ3(d) => ZorroDevice::take_activity(d.as_mut()),
            BoardDevice::Toccata(d) => ZorroDevice::take_activity(d.as_mut()),
            #[cfg(feature = "mhi")]
            BoardDevice::Mhi(d) => ZorroDevice::take_activity(d.as_mut()),
            #[cfg(feature = "cd32-fmv")]
            BoardDevice::Cd32Fmv(d) => ZorroDevice::take_activity(d.as_mut()),
            BoardDevice::Copperhf(d) => ZorroDevice::take_activity(d),
            BoardDevice::Sf2000Sd(d) => ZorroDevice::take_activity(d),
            #[cfg(feature = "c3d")]
            BoardDevice::C3d(d) => ZorroDevice::take_activity(d.as_mut()),
            BoardDevice::Flyer(d) => ZorroDevice::take_activity(d.as_mut()),
        }
    }

    fn take_pending_dma_writes(&mut self) -> Vec<PendingDmaWrite> {
        match self {
            BoardDevice::A2091(d) => ZorroDevice::take_pending_dma_writes(d),
            BoardDevice::A4091(d) => ZorroDevice::take_pending_dma_writes(d),
            BoardDevice::A2065(d) => ZorroDevice::take_pending_dma_writes(d),
            #[cfg(feature = "wasm-boards")]
            BoardDevice::Wasm(d) => ZorroDevice::take_pending_dma_writes(d),
            BoardDevice::Filesys(d) => ZorroDevice::take_pending_dma_writes(d),
            BoardDevice::Z3660(d) => ZorroDevice::take_pending_dma_writes(d),
            BoardDevice::Picasso2(d) => ZorroDevice::take_pending_dma_writes(d.as_mut()),
            BoardDevice::IdeZorro(d) => ZorroDevice::take_pending_dma_writes(d),
            BoardDevice::GraffityZ2(d) => ZorroDevice::take_pending_dma_writes(d.as_mut()),
            BoardDevice::GraffityZ3(d) => ZorroDevice::take_pending_dma_writes(d.as_mut()),
            BoardDevice::Toccata(d) => ZorroDevice::take_pending_dma_writes(d.as_mut()),
            #[cfg(feature = "mhi")]
            BoardDevice::Mhi(d) => ZorroDevice::take_pending_dma_writes(d.as_mut()),
            #[cfg(feature = "cd32-fmv")]
            BoardDevice::Cd32Fmv(d) => ZorroDevice::take_pending_dma_writes(d.as_mut()),
            BoardDevice::Copperhf(d) => ZorroDevice::take_pending_dma_writes(d),
            BoardDevice::Sf2000Sd(d) => ZorroDevice::take_pending_dma_writes(d),
            #[cfg(feature = "c3d")]
            BoardDevice::C3d(d) => ZorroDevice::take_pending_dma_writes(d.as_mut()),
            BoardDevice::Flyer(d) => ZorroDevice::take_pending_dma_writes(d.as_mut()),
        }
    }

    fn reset(&mut self) {
        match self {
            BoardDevice::A2091(d) => ZorroDevice::reset(d),
            BoardDevice::A4091(d) => ZorroDevice::reset(d),
            BoardDevice::A2065(d) => ZorroDevice::reset(d),
            #[cfg(feature = "wasm-boards")]
            BoardDevice::Wasm(d) => ZorroDevice::reset(d),
            BoardDevice::Filesys(d) => ZorroDevice::reset(d),
            BoardDevice::Z3660(d) => ZorroDevice::reset(d),
            BoardDevice::Picasso2(d) => ZorroDevice::reset(d.as_mut()),
            BoardDevice::IdeZorro(d) => ZorroDevice::reset(d),
            BoardDevice::GraffityZ2(d) => ZorroDevice::reset(d.as_mut()),
            BoardDevice::GraffityZ3(d) => ZorroDevice::reset(d.as_mut()),
            BoardDevice::Toccata(d) => ZorroDevice::reset(d.as_mut()),
            #[cfg(feature = "mhi")]
            BoardDevice::Mhi(d) => ZorroDevice::reset(d.as_mut()),
            #[cfg(feature = "cd32-fmv")]
            BoardDevice::Cd32Fmv(d) => ZorroDevice::reset(d.as_mut()),
            BoardDevice::Copperhf(d) => ZorroDevice::reset(d),
            BoardDevice::Sf2000Sd(d) => ZorroDevice::reset(d),
            #[cfg(feature = "c3d")]
            BoardDevice::C3d(d) => ZorroDevice::reset(d.as_mut()),
            BoardDevice::Flyer(d) => ZorroDevice::reset(d.as_mut()),
        }
    }

    fn kind(&self) -> &'static str {
        match self {
            BoardDevice::A2091(d) => ZorroDevice::kind(d),
            BoardDevice::A4091(d) => ZorroDevice::kind(d),
            BoardDevice::A2065(d) => ZorroDevice::kind(d),
            #[cfg(feature = "wasm-boards")]
            BoardDevice::Wasm(d) => ZorroDevice::kind(d),
            BoardDevice::Filesys(d) => ZorroDevice::kind(d),
            BoardDevice::Z3660(d) => ZorroDevice::kind(d),
            BoardDevice::Picasso2(d) => ZorroDevice::kind(d.as_ref()),
            BoardDevice::IdeZorro(d) => ZorroDevice::kind(d),
            BoardDevice::GraffityZ2(d) => ZorroDevice::kind(d.as_ref()),
            BoardDevice::GraffityZ3(d) => ZorroDevice::kind(d.as_ref()),
            BoardDevice::Toccata(d) => ZorroDevice::kind(d.as_ref()),
            #[cfg(feature = "mhi")]
            BoardDevice::Mhi(d) => ZorroDevice::kind(d.as_ref()),
            #[cfg(feature = "cd32-fmv")]
            BoardDevice::Cd32Fmv(d) => ZorroDevice::kind(d.as_ref()),
            BoardDevice::Copperhf(d) => ZorroDevice::kind(d),
            BoardDevice::Sf2000Sd(d) => ZorroDevice::kind(d),
            #[cfg(feature = "c3d")]
            BoardDevice::C3d(d) => ZorroDevice::kind(d.as_ref()),
            BoardDevice::Flyer(d) => ZorroDevice::kind(d.as_ref()),
        }
    }
}

impl BoardDevice {
    /// The firmware this board serves from the binary rather than from its
    /// own serialized state ([`BuiltinRom`]). Every board is listed so a new
    /// one has to decide: a board that keeps its ROM bytes in a serialized
    /// field (or maps none) has nothing here.
    pub fn builtin_roms(&self) -> Vec<BuiltinRom> {
        match self {
            BoardDevice::Copperhf(_) => vec![BuiltinRom::Copperhf],
            #[cfg(feature = "wasm-boards")]
            BoardDevice::Wasm(d) => d.builtin_roms(),
            BoardDevice::A2091(_)
            | BoardDevice::A4091(_)
            | BoardDevice::A2065(_)
            | BoardDevice::Filesys(_)
            | BoardDevice::Z3660(_)
            | BoardDevice::Picasso2(_)
            | BoardDevice::IdeZorro(_)
            | BoardDevice::GraffityZ2(_)
            | BoardDevice::GraffityZ3(_)
            | BoardDevice::Toccata(_)
            | BoardDevice::Sf2000Sd(_)
            | BoardDevice::Flyer(_) => Vec::new(),
            #[cfg(feature = "c3d")]
            BoardDevice::C3d(_) => Vec::new(),
            #[cfg(feature = "mhi")]
            BoardDevice::Mhi(_) => Vec::new(),
            #[cfg(feature = "cd32-fmv")]
            BoardDevice::Cd32Fmv(_) => Vec::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::zorro::ZorroChain;

    fn mem_with(chip: usize, slow: usize) -> Memory {
        Memory {
            chip_ram: vec![0u8; chip],
            slow_ram: vec![0u8; slow],
            mb_ram: Vec::new(),
            accel_ram: Vec::new(),
            rom: Vec::new(),
            overlay: false,
            zorro: ZorroChain::default(),
            extended_rom: Vec::new(),
            extended_rom_base: 0,
            wcs: Vec::new(),
            wcs_write_protected: false,
        }
    }

    #[test]
    fn dma_word_round_trips_chip_and_slow_ram() {
        let mut mem = mem_with(0x100, 0x100);
        assert!(dma_write_word(&mut mem, 0x10, 0xBEEF));
        assert_eq!(dma_read_word(&mem, 0x10), Some(0xBEEF));
        assert_eq!(mem.chip_ram[0x10], 0xBE);
        assert_eq!(mem.chip_ram[0x11], 0xEF);

        let slow = SLOW_RAM_BASE as u32;
        assert!(dma_write_word(&mut mem, slow + 0x20, 0x1234));
        assert_eq!(dma_read_word(&mem, slow + 0x20), Some(0x1234));
        assert_eq!(mem.slow_ram[0x20], 0x12);
    }

    #[test]
    fn dma_round_trips_motherboard_and_accelerator_ram() {
        // A Zorro III bus master (the A4091) reaches the 32-bit motherboard and
        // accelerator fast-RAM banks. The A4000 profile fits its stock RAM
        // there, so a driver's DMA buffers land in these banks; a decode that
        // stopped at slow RAM read them back as 0xFF and dropped writes.
        let mut mem = mem_with(0x100, 0x100);
        mem.mb_ram = vec![0u8; 0x100];
        mem.accel_ram = vec![0u8; 0x100];

        let mb = mem.mb_ram_base() as u32;
        assert!(dma_write_word(&mut mem, mb + 0x40, 0xCAFE));
        assert_eq!(dma_read_word(&mem, mb + 0x40), Some(0xCAFE));
        assert!(dma_write_byte(&mut mem, mb + 0x42, 0x5A));
        assert_eq!(dma_read_byte(&mem, mb + 0x42), Some(0x5A));

        let accel = ACCEL_RAM_BASE as u32;
        assert!(dma_write_word(&mut mem, accel + 0x08, 0xF00D));
        assert_eq!(dma_read_word(&mem, accel + 0x08), Some(0xF00D));
        assert!(dma_write_byte(&mut mem, accel + 0x0A, 0xA5));
        assert_eq!(dma_read_byte(&mem, accel + 0x0A), Some(0xA5));
    }

    #[test]
    fn word_access_needs_both_bytes_in_range() {
        // chip_ram is 0x100 bytes: the last word starts at 0xFE (0xFE,0xFF in
        // range); a word at 0xFF would need byte 0x100, which is out of range,
        // and 0xFF is not in slow or Zorro space either, so it is unmapped.
        let mut mem = mem_with(0x100, 0x100);
        assert!(dma_write_word(&mut mem, 0xFE, 0xAA55));
        assert_eq!(dma_read_word(&mem, 0xFE), Some(0xAA55));
        assert_eq!(dma_read_word(&mem, 0xFF), None);
        assert!(!dma_write_word(&mut mem, 0xFF, 0x0000));
    }

    #[test]
    fn byte_read_includes_the_last_byte_a_word_cannot() {
        // The byte decode (CDTV peek) accepts the final byte 0xFF that the word
        // decode rejects -- the bounds genuinely differ.
        let mut mem = mem_with(0x100, 0x100);
        mem.chip_ram[0xFF] = 0x7E;
        assert_eq!(dma_read_byte(&mem, 0xFF), Some(0x7E));
        assert_eq!(dma_read_byte(&mem, 0x100), None);
    }

    #[test]
    fn unmapped_addresses_report_none() {
        let mut mem = mem_with(0x100, 0x100);
        // Between chip top and slow base: nothing backs it.
        assert_eq!(dma_read_word(&mem, 0x0040_0000), None);
        assert_eq!(dma_read_byte(&mem, 0x0040_0000), None);

        // The top of the 32-bit space is above the fitted banks; the offset
        // bound must reject it without overflowing `a + 1`.
        mem.mb_ram = vec![0u8; 0x100];
        mem.accel_ram = vec![0u8; 0x100];
        assert_eq!(dma_read_word(&mem, 0xFFFF_FFFF), None);
        assert_eq!(dma_read_byte(&mem, 0xFFFF_FFFF), None);
    }

    // -- Bulk DMA: the single-slice fast path vs the per-byte decode -----
    //
    // `DeviceHost::dma_read`/`dma_write` resolve a whole span to one RAM
    // bank and do a single slice copy where they can, falling back to the
    // per-byte decode otherwise. That fast path is a pure speed change:
    // every case below asserts it is byte-identical to the per-byte loop it
    // replaces, which these tests keep a reference copy of.

    /// The per-byte decode the bulk helpers are optimising, kept verbatim
    /// as the definition of correct so the fast path can be differentially
    /// compared against it.
    fn reference_read(mem: &Memory, addr: u32, len: usize) -> Vec<u8> {
        (0..len)
            .map(|i| dma_read_byte(mem, addr.wrapping_add(i as u32)).unwrap_or(0xFF))
            .collect()
    }

    fn reference_write(mem: &mut Memory, addr: u32, buf: &[u8]) {
        for (i, b) in buf.iter().enumerate() {
            dma_write_byte(mem, addr.wrapping_add(i as u32), *b);
        }
    }

    /// Chip, slow, motherboard and accelerator RAM all fitted and filled
    /// with a per-bank pattern, plus a configured Zorro board RAM window,
    /// so a span can be aimed at any bank and a wrong-bank copy shows up as
    /// wrong bytes rather than coincidentally-equal zeroes.
    fn mem_all_banks() -> Memory {
        let mut mem = mem_with(0x200, 0x200);
        mem.mb_ram = vec![0u8; 0x200];
        mem.accel_ram = vec![0u8; 0x200];
        for (i, b) in mem.chip_ram.iter_mut().enumerate() {
            *b = 0x10u8.wrapping_add(i as u8);
        }
        for (i, b) in mem.slow_ram.iter_mut().enumerate() {
            *b = 0x40u8.wrapping_add(i as u8);
        }
        for (i, b) in mem.mb_ram.iter_mut().enumerate() {
            *b = 0x70u8.wrapping_add(i as u8);
        }
        for (i, b) in mem.accel_ram.iter_mut().enumerate() {
            *b = 0xA0u8.wrapping_add(i as u8);
        }
        mem.zorro
            .add_board_configured_at(
                crate::zorro::BoardSpec::fast_ram(64 * 1024),
                ZORRO_TEST_BASE,
            )
            .expect("configuring the test board");
        if let Some((board, _)) = mem.zorro.region_at(ZORRO_TEST_BASE, 1) {
            for (i, b) in mem.zorro.board_ram_mut(board).iter_mut().enumerate() {
                *b = 0xD0u8.wrapping_add(i as u8);
            }
        }
        mem
    }

    const ZORRO_TEST_BASE: u32 = 0x0020_0000;

    /// Reads: the fast path must agree with the per-byte decode for a span
    /// wholly inside each bank, one straddling two banks, one running from
    /// mapped into unmapped space, one entirely unmapped, one that wraps the
    /// 32-bit address space, and an empty one.
    #[test]
    fn bulk_dma_read_matches_the_per_byte_decode_across_every_span_shape() {
        let mem = mem_all_banks();
        let slow = SLOW_RAM_BASE as u32;
        let accel = ACCEL_RAM_BASE as u32;
        let mb = mem.mb_ram_base() as u32;

        let cases: &[(u32, usize, &str)] = &[
            (0, 0, "empty"),
            (0x10, 16, "inside chip"),
            (0, 0x200, "exactly all of chip"),
            (0x1F0, 32, "chip running off its end into unmapped space"),
            (slow + 0x10, 16, "inside slow"),
            (slow + 0x1F0, 32, "slow running off its end"),
            (mb + 0x10, 16, "inside motherboard"),
            (mb + 0x1F0, 32, "motherboard running into accelerator"),
            (accel + 0x10, 16, "inside accelerator"),
            (accel + 0x1F0, 32, "accelerator running off its end"),
            (ZORRO_TEST_BASE + 0x10, 16, "inside the Zorro board window"),
            (
                ZORRO_TEST_BASE - 8,
                32,
                "unmapped running into the Zorro window",
            ),
            (0x0050_0000, 16, "entirely unmapped"),
            (0xFFFF_FFF8, 16, "wrapping the 32-bit address space"),
            (0xFFFF_FFFF, 1, "the single top byte"),
        ];

        for &(addr, len, what) in cases {
            let mut actual = vec![0u8; len];
            {
                let mut probe = mem_all_banks();
                let host = DeviceHost::new(&mut probe);
                host.dma_read(addr, &mut actual);
            }
            let expected = reference_read(&mem, addr, len);
            assert_eq!(actual, expected, "read mismatch: {what} ({addr:#x}, {len})");
        }
    }

    /// Writes: the same span shapes, asserting the resulting memory image is
    /// byte-identical to the per-byte decode's -- including that the tail of
    /// a span running into unmapped space is dropped rather than landing
    /// somewhere it should not.
    #[test]
    fn bulk_dma_write_matches_the_per_byte_decode_across_every_span_shape() {
        let base = mem_all_banks();
        let slow = SLOW_RAM_BASE as u32;
        let accel = ACCEL_RAM_BASE as u32;
        let mb = base.mb_ram_base() as u32;

        let cases: &[(u32, usize, &str)] = &[
            (0, 0, "empty"),
            (0x10, 16, "inside chip"),
            (0, 0x200, "exactly all of chip"),
            (0x1F0, 32, "chip running off its end into unmapped space"),
            (slow + 0x10, 16, "inside slow"),
            (slow + 0x1F0, 32, "slow running off its end"),
            (mb + 0x10, 16, "inside motherboard"),
            (mb + 0x1F0, 32, "motherboard running into accelerator"),
            (accel + 0x10, 16, "inside accelerator"),
            (accel + 0x1F0, 32, "accelerator running off its end"),
            (ZORRO_TEST_BASE + 0x10, 16, "inside the Zorro board window"),
            (
                ZORRO_TEST_BASE - 8,
                32,
                "unmapped running into the Zorro window",
            ),
            (0x0050_0000, 16, "entirely unmapped"),
            (0xFFFF_FFF8, 16, "wrapping the 32-bit address space"),
            (0xFFFF_FFFF, 1, "the single top byte"),
        ];

        for &(addr, len, what) in cases {
            let payload: Vec<u8> = (0..len).map(|i| 0xE0u8.wrapping_add(i as u8)).collect();

            let mut fast = mem_all_banks();
            {
                let mut host = DeviceHost::new(&mut fast);
                host.dma_write(addr, &payload);
            }
            let mut slow_ref = mem_all_banks();
            reference_write(&mut slow_ref, addr, &payload);

            assert_eq!(
                fast.chip_ram, slow_ref.chip_ram,
                "chip mismatch: {what} ({addr:#x}, {len})"
            );
            assert_eq!(
                fast.slow_ram, slow_ref.slow_ram,
                "slow mismatch: {what} ({addr:#x}, {len})"
            );
            assert_eq!(
                fast.mb_ram, slow_ref.mb_ram,
                "motherboard mismatch: {what} ({addr:#x}, {len})"
            );
            assert_eq!(
                fast.accel_ram, slow_ref.accel_ram,
                "accelerator mismatch: {what} ({addr:#x}, {len})"
            );
            let fast_board = fast.zorro.region_at(ZORRO_TEST_BASE, 1).map(|(b, _)| b);
            let ref_board = slow_ref.zorro.region_at(ZORRO_TEST_BASE, 1).map(|(b, _)| b);
            assert_eq!(fast_board, ref_board);
            if let (Some(f), Some(r)) = (fast_board, ref_board) {
                assert_eq!(
                    fast.zorro.board_ram(f),
                    slow_ref.zorro.board_ram(r),
                    "Zorro board mismatch: {what} ({addr:#x}, {len})"
                );
            }
        }
    }

    /// A sweep over a range of addresses and lengths around every bank
    /// boundary: the cheapest way to be sure the fast path's containment
    /// arithmetic has no off-by-one the hand-picked cases above miss.
    #[test]
    fn bulk_dma_matches_the_per_byte_decode_over_a_boundary_sweep() {
        let base = mem_all_banks();
        let boundaries = [
            0u32,
            0x200,
            SLOW_RAM_BASE as u32,
            SLOW_RAM_BASE as u32 + 0x200,
            base.mb_ram_base() as u32,
            ACCEL_RAM_BASE as u32,
            ACCEL_RAM_BASE as u32 + 0x200,
            ZORRO_TEST_BASE,
        ];
        for b in boundaries {
            for delta in -4i64..=4 {
                let addr = (b as i64 + delta) as u32;
                for len in [0usize, 1, 2, 3, 4, 7, 8, 15, 16] {
                    let mut actual = vec![0u8; len];
                    {
                        let mut probe = mem_all_banks();
                        let host = DeviceHost::new(&mut probe);
                        host.dma_read(addr, &mut actual);
                    }
                    assert_eq!(
                        actual,
                        reference_read(&base, addr, len),
                        "read sweep mismatch at {addr:#x} len {len}"
                    );

                    let payload: Vec<u8> = (0..len).map(|i| 0x5Au8.wrapping_add(i as u8)).collect();
                    let mut fast = mem_all_banks();
                    {
                        let mut host = DeviceHost::new(&mut fast);
                        host.dma_write(addr, &payload);
                    }
                    let mut slow_ref = mem_all_banks();
                    reference_write(&mut slow_ref, addr, &payload);
                    assert_eq!(
                        (
                            &fast.chip_ram,
                            &fast.slow_ram,
                            &fast.mb_ram,
                            &fast.accel_ram
                        ),
                        (
                            &slow_ref.chip_ram,
                            &slow_ref.slow_ram,
                            &slow_ref.mb_ram,
                            &slow_ref.accel_ram
                        ),
                        "write sweep mismatch at {addr:#x} len {len}"
                    );
                }
            }
        }
    }

    /// `dma_write` reports that the board reached for guest memory whether
    /// or not any byte actually landed -- the CPU bus's cache invalidation
    /// depends on it, and the fast path's early return must not skip it.
    #[test]
    fn bulk_dma_write_reports_touching_memory_even_when_entirely_unmapped() {
        let mut mem = mem_all_banks();
        let mut host = DeviceHost::new(&mut mem);
        host.dma_write(0x0050_0000, &[1, 2, 3, 4]); // unmapped
        assert!(host.touched_memory());
        assert!(host.wrote_memory());
    }

    /// The differential tests above would all still pass if the fast path
    /// never fired and every transfer fell back to the per-byte decode --
    /// correct, but with none of the point of this change. This pins down
    /// which spans actually take it, so a regression that quietly disables
    /// it is a test failure rather than an invisible slowdown.
    #[test]
    fn the_bulk_dma_fast_path_is_actually_taken_for_an_in_bank_span() {
        let mem = mem_all_banks();
        let slow = SLOW_RAM_BASE as u32;
        let accel = ACCEL_RAM_BASE as u32;
        let mb = mem.mb_ram_base() as u32;
        let zorro_board = mem
            .zorro
            .region_at(ZORRO_TEST_BASE, 1)
            .map(|(b, _)| b)
            .expect("the test board is configured");

        assert_eq!(dma_span_region(&mem, 0x10, 16), Some(DmaRegion::Chip(0x10)));
        assert_eq!(
            dma_span_region(&mem, slow + 0x10, 16),
            Some(DmaRegion::Slow(0x10))
        );
        assert_eq!(
            dma_span_region(&mem, mb + 0x10, 16),
            Some(DmaRegion::Mb(0x10))
        );
        assert_eq!(
            dma_span_region(&mem, accel + 0x10, 16),
            Some(DmaRegion::Accel(0x10))
        );
        assert_eq!(
            dma_span_region(&mem, ZORRO_TEST_BASE + 0x10, 16),
            Some(DmaRegion::Zorro {
                board: zorro_board,
                off: 0x10
            })
        );

        // The real C3D shape this change exists for: a whole command ring
        // fetched out of one bank in a single copy.
        assert!(dma_span_region(&mem, 0, 0x200).is_some());

        // And the cases that must still decline.
        assert_eq!(
            dma_span_region(&mem, 0x1F0, 32),
            None,
            "off the end of chip"
        );
        assert_eq!(dma_span_region(&mem, 0xFFFF_FFF8, 16), None, "wrapping");
        assert_eq!(dma_span_region(&mem, 0x0050_0000, 16), None, "unmapped");
    }

    /// A zero-length transfer is a no-op on both paths, and must not set
    /// `dma_read` up to copy from a region it never resolved.
    #[test]
    fn bulk_dma_zero_length_is_a_no_op() {
        let before = mem_all_banks();
        let mut mem = mem_all_banks();
        {
            let mut host = DeviceHost::new(&mut mem);
            host.dma_write(0x10, &[]);
            let mut empty: [u8; 0] = [];
            host.dma_read(0x10, &mut empty);
        }
        assert_eq!(mem.chip_ram, before.chip_ram);
        assert_eq!(dma_span_region(&before, 0x10, 0), None);
    }

    #[test]
    fn dma_ram_spans_one_bank_and_never_a_range_that_straddles_two() {
        let mut mem = mem_with(0x100, 0x100);
        mem.mb_ram = vec![0u8; 0x100];
        mem.accel_ram = vec![0u8; 0x100];
        for (i, b) in mem.chip_ram.iter_mut().enumerate() {
            *b = i as u8;
        }
        let slow = SLOW_RAM_BASE as u32;
        let mb = mem.mb_ram_base() as u32;
        let accel = ACCEL_RAM_BASE as u32;
        let host = DeviceHost::new(&mut mem);

        assert_eq!(host.dma_ram(0x10, 4), Some(&[0x10, 0x11, 0x12, 0x13][..]));
        // Exactly to the top of a bank is inside it; one byte more is not.
        assert_eq!(host.dma_ram(0xF0, 0x10).map(<[u8]>::len), Some(0x10));
        assert_eq!(host.dma_ram(0xF0, 0x11), None);
        assert!(host.dma_ram(slow + 0x80, 0x80).is_some());
        assert!(host.dma_ram(accel, 0x100).is_some());
        // The motherboard bank ends where the accelerator bank begins: a
        // range across the join is two banks, left to the word loop.
        assert!(host.dma_ram(mb + 0xF0, 0x10).is_some());
        assert_eq!(host.dma_ram(mb + 0xF0, 0x20), None);
        // Unmapped space, and a range that runs into it.
        assert_eq!(host.dma_ram(0x0040_0000, 2), None);
        assert_eq!(host.dma_ram(slow + 0xF0, 0x20), None);
        assert_eq!(host.dma_ram(0xFFFF_FFF0, 0x20), None);
    }

    #[test]
    fn dma_ram_stops_at_the_top_of_the_address_space() {
        // A guest may configure a Zorro III RAM board at the very top, so
        // its window reaches past 4 GB. DMA wraps to chip RAM there, so a
        // range across the top must take the wrapping byte/word path
        // rather than one copy out of the board.
        let mut mem = mem_with(0x100, 0);
        mem.zorro
            .add_board(crate::zorro::BoardSpec::z3_ram(128 * 1024))
            .unwrap();
        // er_Z3BaseAddress (offset 0x44): a word write assigns the base.
        mem.zorro
            .config_write(crate::zorro::AUTOCONFIG_BASE + 0x44, 2, 0xFFFF);
        assert_eq!(mem.zorro.region_at(0xFFFF_FFF0, 0x20), Some((0, 0xFFF0)));
        let data: Vec<u8> = (1..=0x20u8).collect();
        {
            let mut host = DeviceHost::new(&mut mem);
            assert_eq!(host.dma_ram(0xFFFF_FFE0, 0x20).map(<[u8]>::len), Some(0x20));
            assert_eq!(host.dma_ram(0xFFFF_FFF0, 0x20), None);
            assert!(host.dma_ram_mut(0xFFFF_FFF0, 0x20).is_none());
            host.dma_write(0xFFFF_FFF0, &data);
            let mut back = vec![0u8; data.len()];
            host.dma_read(0xFFFF_FFF0, &mut back);
            assert_eq!(back, data);
        }
        assert_eq!(mem.zorro.board_ram(0)[0xFFF0..0x1_0000], data[..0x10]);
        assert_eq!(mem.chip_ram[..0x10], data[0x10..]);
        assert!(mem.zorro.board_ram(0)[0x1_0000..].iter().all(|&b| b == 0));
    }

    #[test]
    fn dma_ram_mut_counts_as_a_dma_write_only_when_it_resolves() {
        let mut mem = mem_with(0x100, 0);
        let mut host = DeviceHost::new(&mut mem);
        assert!(host.dma_ram_mut(0xF0, 0x20).is_none());
        assert!(!host.wrote_memory());
        host.dma_ram_mut(0x20, 4)
            .unwrap()
            .copy_from_slice(&[1, 2, 3, 4]);
        assert!(host.wrote_memory() && host.touched_memory());
        assert_eq!(mem.chip_ram[0x20..0x24], [1, 2, 3, 4]);
    }

    #[test]
    fn bulk_dma_honours_an_ovr_board_over_chip_ram() {
        // A board asserting /OVR answers its window ahead of chip RAM, for a
        // bulk transfer as for the per-byte decode.
        let mut mem = mem_with(0x20000, 0);
        mem.zorro.controller = crate::buster::Revision::A2000;
        let mut ram = crate::zorro::BoardSpec::fast_ram(65536);
        ram.timing.ovr = true;
        mem.zorro.add_board_configured_at(ram, 0x10000).unwrap();
        let data: Vec<u8> = (1..=0x20u8).collect();
        {
            let mut host = DeviceHost::new(&mut mem);
            host.dma_write(0x10000, &data);
            let mut back = vec![0u8; data.len()];
            host.dma_read(0x10000, &mut back);
            assert_eq!(back, data);
            assert_eq!(host.dma_read_byte(0x10003), Some(4));
        }
        assert_eq!(mem.zorro.board_ram(0)[..0x20], data[..]);
        assert!(mem.chip_ram[0x10000..0x10020].iter().all(|&b| b == 0));
    }

    #[test]
    fn a_ram_span_write_is_one_copy_inside_a_bank_and_refused_past_its_end() {
        let mut mem = mem_with(0x100, 0);
        assert!(dma_write_ram_span(&mut mem, 0x10, &[1, 2, 3, 4]));
        assert_eq!(mem.chip_ram[0x10..0x14], [1, 2, 3, 4]);
        // Runs off the end of chip RAM: nothing is written, so the caller's
        // per-byte fallback decides byte by byte.
        assert!(!dma_write_ram_span(&mut mem, 0xFE, &[9, 9, 9, 9]));
        assert_eq!(mem.chip_ram[0xFE..], [0, 0]);
    }

    #[test]
    fn bulk_byte_dma_matches_byte_at_a_time_inside_and_across_banks() {
        let mut mem = mem_with(0x100, 0x100);
        mem.mb_ram = vec![0u8; 0x100];
        mem.accel_ram = vec![0u8; 0x100];
        let mb = mem.mb_ram_base() as u32;
        let data: Vec<u8> = (0..0x40u8).map(|b| b ^ 0x5A).collect();
        {
            let mut host = DeviceHost::new(&mut mem);
            // Inside one bank (one copy) and across the motherboard/
            // accelerator join (byte at a time): both land every byte.
            host.dma_write(0x40, &data);
            host.dma_write(mb + 0xE0, &data);
            let mut back = vec![0u8; data.len()];
            host.dma_read(0x40, &mut back);
            assert_eq!(back, data);
            host.dma_read(mb + 0xE0, &mut back);
            assert_eq!(back, data);
            // Running off the top of chip RAM: the unmapped bytes read as
            // 0xFF, as they always have.
            let mut tail = vec![0u8; 0x20];
            host.dma_read(0xF0, &mut tail);
            assert_eq!(tail[..0x10], [0u8; 0x10]);
            assert_eq!(tail[0x10..], [0xFFu8; 0x10]);
        }
        assert_eq!(mem.chip_ram[0x40..0x80], data[..]);
        assert_eq!(mem.mb_ram[0xE0..], data[..0x20]);
        assert_eq!(mem.accel_ram[..0x20], data[0x20..]);
    }
}
