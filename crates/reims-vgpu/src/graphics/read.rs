//! [`DisplayRead`]: what a graphics device's display shows, read back for the host
//! ([`super::GraphicsDevice::read_display`]; QEMU's console, and its screendump, read it).
//!
//! **What a read draws.** The window's own draw ([`ScanoutDraw::encode_shown`]): the guest's
//! scanout, or the IOSurface its display pipe presents, through the display's colour, into a
//! texture of the display's mode, the size the guest is told (the window's size in pixels, or
//! the config's headless mode without a window, `GraphicsConfig::headless_mode` or the display's
//! own of `GraphicsConfig::headless_modes`, 1920 × 1080 where it gives none, sized to the
//! display's scanout room on a device of several displays: `reims-vgpu-graphics`'
//! `display::offered_in`), placed and clipped as in a
//! drawable of that size: a frame of the guest's smaller mode is drawn scaled over the whole
//! texture (`sink`'s module doc, "Sizes"), as the window shows it. Where the
//! guest has no scanout and presents no surface the display shows black, and so does the read,
//! as it does where the platform refuses the display's view of a presented surface (`sink`'s
//! module doc, "The display's view").
//! While the display's panel is off (the guest's display asleep) the draw clears the texture to
//! black, and the read is black whatever the guest shows. Where the platform refuses a pass or a
//! command of the draw with no death (`Encoded`; on the Vulkan platform, counted where it stopped,
//! and the command buffer still completes), the texture would hold what it held, the last read's
//! pixels, so the read fails as a refused draw does, with nothing committed or written.
//! The texture is BGRA8, shared, a render target, and is read
//! once the draw has finished on the GPU: rows of `width * 4` bytes, B, G, R and A in memory.
//!
//! **What it touches.** Nothing the guest or the window sees. Its draws go on a queue of their
//! own, which the platform may share with other command queues ([`ScanoutDraw::for_reads`]),
//! made at the first read over the scanout and the presents the window draws, and answer no
//! present; the mode the guest is told is the screen's, which a read only
//! asks. A read holds the presented surface's block while its draw reads it, as a window's draw
//! does, so a release of the block is answered once that GPU copy has finished. Reads run one
//! at a time, and keep their texture for the next read of the same size.
//!
//! **Exports** (WSM, Windows). A host that encodes the frames on the GPU (WSM's `wsm remote`,
//! H.264 through the GPU's encoder) gives a display up to [`DISPLAY_EXPORT_SLOTS`] targets: BGRA8
//! Direct3D 11 textures it made on the device's own adapter ([`DisplayRead::adapter_luid`]) and
//! shares by NT handle, which the platform imports (`GpuDevice::import_d3d11_surface`). A read
//! asked to export into one ([`DisplayRead::read_export`]) copies its texture into the target in
//! the same command buffer, after the draw, and the read's wait for that command buffer covers the
//! copy: once the read returns, the target holds the frame read, and the platform has handed the
//! texture's memory back to Direct3D 11 (its acquire and release around each submission). The host
//! orders its own reads of a target after that return, and the next read that exports into it
//! after its own reads have completed on the GPU; no keyed mutex is used. A read with no draw (a
//! display that shows nothing: black) and a target of another size than the read's export nothing.

use std::sync::{Arc, OnceLock};

use reims_vgpu_graphics::display::offered_in;
use reims_vgpu_graphics::region::Region;
use reims_vgpu_graphics::{ScanoutRoom, Screen};
use reims_vgpu_vulkan::core::platform::command::CommandBuffer as _;
use reims_vgpu_vulkan::core::platform::descriptor::TextureDescriptor as _;
use reims_vgpu_vulkan::core::platform::device::GpuDevice as _;
use reims_vgpu_vulkan::core::platform::types::CommandBufferStatus;
use reims_vgpu_vulkan::core::platform::{Encoded, Platform};
use reims_vgpu_vulkan::core::raise::OnFault;
use reims_vgpu_vulkan::core::sync::Mutex;
use reims_vgpu_vulkan::rt_platform::fault::Role;
use reims_vgpu_window::PixelRect;

use super::fault_walk::{HostObject, name_role};
use super::sink::ScanoutDraw;
use super::{Presented, Shown};
use crate::entry::no_catch;
use crate::error::Error;
use crate::platform::ApiPlatform;

/// The largest width or height of a read's texture.
const MAX_READ_SIZE: u32 = 16384;

/// `MTLPixelFormatBGRA8Unorm`.
const BGRA8_UNORM: u64 = 80;
/// `MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget`, a frame target's.
const READ_USAGE: u64 = 0x1 | 0x4;
/// `MTLResourceStorageModeShared`, a frame target's.
const READ_RESOURCE_OPTIONS: u64 = 0;
/// A pixel the display shows where it shows nothing: opaque black, B, G, R, A.
const BLACK: [u8; 4] = [0, 0, 0, 0xff];

/// How many export targets a display takes (the module doc, "Exports").
pub const DISPLAY_EXPORT_SLOTS: u32 = 4;

/// The `BindFlags` an export target's Direct3D 11 texture is made with, at least
/// (`D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET`): the uses its texture asks
/// ([`READ_USAGE`]), as the read's own texture's.
pub const DISPLAY_EXPORT_BIND_FLAGS: u32 = 0x8 | 0x20;

/// An export target (the module doc, "Exports"): the platform's import of the host's texture, its
/// size, and the device's recoveries when it was imported; a recovery loses it.
#[cfg(windows)]
struct Export<P: ApiPlatform> {
    size: (u32, u32),
    recoveries: u64,
    surface: reims_vgpu_vulkan::core::platform::resource::ImportedSurface<P>,
}

/// A read's texture, with its size and the device's recoveries when it was made
/// (`GpuDevice::recoveries`): a texture made before a recovery is made again, as the draws' kept
/// objects are (`sink`'s module doc, "A recovered device").
type ReadTexture<P> = ((u32, u32, u64), <P as Platform>::Texture);

/// Reads of what a graphics device's display shows (the module doc).
pub(crate) struct DisplayRead<P: ApiPlatform> {
    /// The platform: its default device, which the decoder's textures are on, makes the reads'.
    platform: Arc<P>,
    /// The device's region, whose scanout the draw imports.
    region: Arc<Region>,
    /// The scanout the guest set, as the screen keeps it.
    shown: Arc<Shown>,
    /// The surface the display pipe presents, and the display's colour.
    presented: Arc<Presented<P>>,
    /// The screen, whose mode a read has.
    screen: Arc<dyn Screen>,
    /// The display's scanout room, which the mode is sized to.
    room: ScanoutRoom,
    /// The reads' draw, made at the first; `None` inside where the platform refused it.
    draw: OnceLock<Option<ScanoutDraw<P>>>,
    /// The last read's texture and its size: held through a read, so reads run one at a time.
    texture: Mutex<Option<ReadTexture<P>>>,
    /// The export targets, [`DISPLAY_EXPORT_SLOTS`] of them (the module doc, "Exports").
    #[cfg(windows)]
    exports: Mutex<Vec<Option<Export<P>>>>,
}

impl<P: ApiPlatform> DisplayRead<P> {
    /// Reads of the display `screen` shows, whose scanout room is `room`, over `region`, the
    /// scanout `shown` keeps and the surfaces `presented` shows; nothing is made until the first
    /// read.
    pub(crate) fn new(
        platform: &Arc<P>,
        region: &Arc<Region>,
        shown: &Arc<Shown>,
        presented: &Arc<Presented<P>>,
        screen: Arc<dyn Screen>,
        room: ScanoutRoom,
    ) -> DisplayRead<P> {
        DisplayRead {
            platform: Arc::clone(platform),
            region: Arc::clone(region),
            shown: Arc::clone(shown),
            presented: Arc::clone(presented),
            screen,
            room,
            draw: OnceLock::new(),
            texture: Mutex::new(None),
            #[cfg(windows)]
            exports: Mutex::new((0..DISPLAY_EXPORT_SLOTS).map(|_| None).collect()),
        }
    }

    /// What [`super::GraphicsDevice::display_serial_at`] answers for this display: 0 while it
    /// shows the scanout (or nothing) with its panel on, else a number of the presents shown and
    /// of the panel's state, never 0. With the panel off a read is black whatever the guest
    /// shows, so the number holds until a present or the panel's wake.
    pub(crate) fn serial(&self) -> u64 {
        let asleep = self.shown.asleep();
        if !asleep && !self.presented.shows_surface() {
            return 0;
        }
        (self.presented.shows() << 1 | u64::from(asleep))
            .wrapping_add(1)
            .max(1)
    }

    /// Reads of the display `self` reads, at `screen`'s mode: the Vulkan platform's tests' read at
    /// the size of a window, which a device without one does not have.
    #[cfg(test)]
    pub(crate) fn at_screen(&self, screen: Arc<dyn Screen>) -> DisplayRead<P> {
        DisplayRead::new(
            &self.platform,
            &self.region,
            &self.shown,
            &self.presented,
            screen,
            self.room,
        )
    }

    /// What the display shows now, into the first `width * height * 4` bytes of `dst`, rows of
    /// `width * 4` bytes, BGRA8 (the module doc), with the display's mode, `(width, height)`,
    /// which is returned whatever the result. [`Error::InvalidArgument`], with nothing written,
    /// where `dst` holds fewer bytes; [`Error::Metal`], with nothing written, where the platform
    /// refuses the texture or the draw, a pass or a command of it among them (the module doc);
    /// [`Error::Gpu`] where the draw ended with an error. Waits for the draw on the GPU.
    pub(crate) fn read(&self, dst: &mut [u8]) -> ((u32, u32), Result<(), Error>) {
        let mode = offered_in(self.screen.mode(), self.room);
        let size = (mode.width, mode.height);
        (size, self.read_at(size, dst, None).map(|_| ()))
    }

    /// [`Self::read`], and the frame copied into export target `slot` too (the module doc,
    /// "Exports"): `Ok(true)` once it is there, `Ok(false)` where nothing was exported (no such
    /// target, one of another size or lost to a recovery, a read with no draw, a copy the
    /// platform refused), the read itself as [`Self::read`]'s. [`Error::InvalidArgument`] for a
    /// slot past [`DISPLAY_EXPORT_SLOTS`].
    pub(crate) fn read_export(
        &self,
        dst: &mut [u8],
        slot: u32,
    ) -> ((u32, u32), Result<bool, Error>) {
        let mode = offered_in(self.screen.mode(), self.room);
        let size = (mode.width, mode.height);
        if slot >= DISPLAY_EXPORT_SLOTS {
            return (size, Err(Error::InvalidArgument));
        }
        (size, self.read_at(size, dst, Some(slot as usize)))
    }

    /// The reads' draw, made at the first call: [`Error::Metal`] where the platform refused it.
    fn draw(&self) -> Result<&ScanoutDraw<P>, Error> {
        self.draw
            .get_or_init(|| {
                ScanoutDraw::for_reads(
                    Arc::clone(&self.platform),
                    &self.region,
                    &self.shown,
                    &self.presented,
                )
            })
            .as_ref()
            .ok_or(Error::Metal)
    }

    /// The LUID of the DXGI adapter the reads draw on (the module doc, "Exports"): the adapter an
    /// export target's texture is made on. `None` where the platform knows none, or refused the
    /// draw.
    pub(crate) fn adapter_luid(&self) -> Option<[u8; 8]> {
        let draw = self.draw().ok()?;
        self.platform.adapter_luid(&draw.device)
    }

    /// Export target `slot` (the module doc, "Exports"): the BGRA8 Direct3D 11 texture of
    /// `width` × `height` that `handle` shares, made with `bind_flags`, which hold
    /// [`DISPLAY_EXPORT_BIND_FLAGS`]; `None` empties the slot. The import borrows the handle: the
    /// caller closes it. [`Error::InvalidArgument`] for a slot past [`DISPLAY_EXPORT_SLOTS`], a
    /// size of 0 or past the reads' largest, or bind flags without those; [`Error::Metal`] where
    /// the platform refuses the draw or the import (a texture on another adapter, of another
    /// format), the slot then empty. Waits for a read under way: none uses the slot meanwhile.
    #[cfg(windows)]
    pub(crate) fn set_export(
        &self,
        slot: u32,
        target: Option<(std::os::windows::io::BorrowedHandle<'_>, u32, u32, u32)>,
    ) -> Result<(), Error> {
        use reims_vgpu_vulkan::core::platform::resource::D3d11PlaneDesc;

        let slot = usize::try_from(slot)
            .ok()
            .filter(|&slot| slot < DISPLAY_EXPORT_SLOTS as usize)
            .ok_or(Error::InvalidArgument)?;
        // The read texture's lock, as a read holds it through its copy.
        let _reading = self.texture.lock();
        let mut exports = self.exports.lock();
        exports[slot] = None;
        let Some((handle, width, height, bind_flags)) = target else {
            return Ok(());
        };
        if !(1..=MAX_READ_SIZE).contains(&width)
            || !(1..=MAX_READ_SIZE).contains(&height)
            || bind_flags & DISPLAY_EXPORT_BIND_FLAGS != DISPLAY_EXPORT_BIND_FLAGS
        {
            return Err(Error::InvalidArgument);
        }
        let draw = self.draw()?;
        let plane = D3d11PlaneDesc {
            handle,
            image_format: BGRA8_UNORM,
            pixel_format: BGRA8_UNORM,
            width: u64::from(width),
            height: u64::from(height),
            usage: READ_USAGE,
            bind_flags,
        };
        let made = no_catch(draw.device.import_d3d11_surface(OnFault::Die, &[plane]))
            .filter(|made| made.planes.len() == 1)
            .ok_or(Error::Metal)?;
        exports[slot] = Some(Export {
            size: (width, height),
            recoveries: draw.device.recoveries(),
            surface: made,
        });
        Ok(())
    }

    /// [`Self::read`] at the mode's size `(width, height)`, and into export target `export` where
    /// given (`Ok(true)` once there).
    fn read_at(
        &self,
        (width, height): (u32, u32),
        dst: &mut [u8],
        export: Option<usize>,
    ) -> Result<bool, Error> {
        let row = usize::try_from(width)
            .ok()
            .and_then(|w| w.checked_mul(4))
            .ok_or(Error::InvalidArgument)?;
        let length = usize::try_from(height)
            .ok()
            .and_then(|h| h.checked_mul(row))
            .ok_or(Error::InvalidArgument)?;
        let dst = dst.get_mut(..length).ok_or(Error::InvalidArgument)?;
        if !(1..=MAX_READ_SIZE).contains(&width) || !(1..=MAX_READ_SIZE).contains(&height) {
            return Err(Error::Metal);
        }
        let draw = self.draw()?;
        let mut kept = self.texture.lock();
        let made_for = (width, height, draw.device.recoveries());
        if !kept.as_ref().is_some_and(|(at, _)| *at == made_for) {
            *kept = None;
            *kept = Some((made_for, self.texture_of(draw, width, height)?));
        }
        let Some((_, texture)) = kept.as_ref() else {
            return Err(Error::Metal);
        };
        // The export target, where asked and of the read's size (the module doc, "Exports").
        #[cfg(windows)]
        let exports = self.exports.lock();
        #[cfg(windows)]
        let target = export
            .and_then(|slot| exports.get(slot)?.as_ref())
            .filter(|e| e.size == (width, height) && e.recoveries == made_for.2)
            .and_then(|e| e.surface.planes.first());
        #[cfg(not(windows))]
        let target: Option<&P::Texture> = {
            let _ = export;
            None
        };
        let mut exported = false;
        let whole = PixelRect {
            x: 0,
            y: 0,
            width: u64::from(width),
            height: u64::from(height),
        };
        // The draw, in its refusal scope, as the window's is (`sink`'s module doc, "A refused
        // draw"): a refused one answers that the platform refused the draw, and so does one
        // whose pass or command the platform refused with no death (the module doc).
        let drawn = draw
            .scoped(|| {
                let mut recorded = Encoded::RECORDED;
                let shown = draw.encode_shown(texture, whole, &mut recorded);
                if !recorded.recorded() {
                    return None;
                }
                let Some((command_buffer, hold)) = shown else {
                    return Some(None);
                };
                if let Some(target) = target {
                    exported = export_into::<P>(&command_buffer, texture, target, (width, height));
                }
                no_catch(command_buffer.commit(OnFault::Die));
                no_catch(command_buffer.wait_until_completed(OnFault::Die));
                // The draw has read the surface's block.
                drop(hold);
                Some(Some(command_buffer.status()))
            })
            .ok_or(Error::Metal)?;
        let Some(status) = drawn else {
            // No scanout, no surface, or a surface the display's view of was refused: black.
            for pixel in dst.as_chunks_mut::<4>().0 {
                pixel.copy_from_slice(&BLACK);
            }
            return Ok(false);
        };
        if status == CommandBufferStatus::ERROR {
            return Err(Error::Gpu);
        }
        self.platform.read_pixels(texture, dst, row);
        Ok(exported)
    }

    /// A texture of `width` × `height` for the reads, on the draw's device; [`Error::Metal`]
    /// where the platform refuses it.
    fn texture_of(
        &self,
        draw: &ScanoutDraw<P>,
        width: u32,
        height: u32,
    ) -> Result<P::Texture, Error> {
        // Metal's `+0` descriptor goes at the entry's pool.
        let descriptor = no_catch(self.platform.texture_2d_descriptor(
            OnFault::Die,
            BGRA8_UNORM,
            u64::from(width),
            u64::from(height),
            false,
        ));
        descriptor.set_usage(READ_USAGE);
        descriptor.set_resource_options(READ_RESOURCE_OPTIONS);
        let texture = no_catch(draw.device.new_texture(OnFault::Die, &descriptor));
        let texture = texture.ok_or(Error::Metal)?;
        // A lost device's lines name it so (`fault_walk::name_role`).
        name_role::<P>(Role::ReadTarget, HostObject::Texture(&texture));
        Ok(texture)
    }
}

/// Encodes a copy of `texture` (`width` × `height`) into `target` in `command_buffer`, after what
/// it holds (the module doc, "Exports"): whether the platform recorded it. A refusal is the
/// export's alone: the read goes on.
fn export_into<P: ApiPlatform>(
    command_buffer: &P::CommandBuffer,
    texture: &P::Texture,
    target: &P::Texture,
    (width, height): (u32, u32),
) -> bool {
    use reims_vgpu_vulkan::core::platform::blit::{BlitCmd, BlitEncoder as _};
    use reims_vgpu_vulkan::core::platform::types::{MtlOrigin, MtlSize};

    let Some(blit) = no_catch(command_buffer.blit_encoder(OnFault::Die)) else {
        return false;
    };
    let copied = no_catch(blit.encode(
        OnFault::Die,
        BlitCmd::CopyTextureRegion {
            source_texture: texture,
            source_slice: 0,
            source_level: 0,
            source_origin: MtlOrigin::new(0, 0, 0),
            source_size: MtlSize::new(u64::from(width), u64::from(height), 1),
            destination_texture: target,
            destination_slice: 0,
            destination_level: 0,
            destination_origin: MtlOrigin::new(0, 0, 0),
        },
    ));
    let ended = no_catch(blit.encode(OnFault::Die, BlitCmd::EndEncoding));
    copied.recorded() && ended.recorded()
}
