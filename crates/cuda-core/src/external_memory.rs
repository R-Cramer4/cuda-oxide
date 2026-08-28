/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Importing externally allocated memory (`cuImportExternalMemory`).
//!
//! [`ExternalMemory`] wraps a `CUexternalMemory` handle imported from a POSIX
//! file descriptor exported by another API -- typically a Vulkan
//! `VkDeviceMemory` exported with `VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT`,
//! or a Linux dma-buf. [`ExternalMemory::mapped_buffer`] then maps a byte
//! range of the imported object into device address space via
//! `cuExternalMemoryGetMappedBuffer`, handing back an ordinary
//! [`DeviceBuffer`].
//!
//! Only the POSIX file-descriptor handle types are exposed here
//! ([`ExternalMemoryFdKind::Opaque`], [`ExternalMemoryFdKind::DmaBuf`]).
//! The Windows NT-handle types (`OPAQUE_WIN32*`, `D3D12_*`, `D3D11_*`) and
//! `NVSCIBUF` are platform- or Tegra-specific and out of scope for these
//! wrappers; use [`cuda_bindings::cuImportExternalMemory`] directly for those.
//!
//! # Drop order
//!
//! Every [`DeviceBuffer`] obtained from [`ExternalMemory::mapped_buffer`]
//! must be dropped before the [`ExternalMemory`] it was mapped from --
//! `cuDestroyExternalMemory` requires every buffer and mipmapped array
//! mapped from the object to already be freed. This mirrors the ordering
//! contract in [`crate::vmm`] between a `Mapping` and the
//! `PhysicalAllocation`/`VirtualReservation` it references.

use crate::context::CudaContext;
use crate::device_buffer::{DeviceBuffer, DeviceCopy};
use crate::error::{DriverError, IntoResult};
use std::mem::MaybeUninit;
use std::os::fd::RawFd;
use std::sync::Arc;

/// Which external API produced the file descriptor being imported, mapped to
/// a `CUexternalMemoryHandleType`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExternalMemoryFdKind {
    /// An opaque POSIX file descriptor from a graphics API's external memory
    /// export (`CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD`) -- e.g. Vulkan's
    /// `VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT`.
    Opaque,
    /// A Linux dma-buf file descriptor
    /// (`CU_EXTERNAL_MEMORY_HANDLE_TYPE_DMABUF_FD`).
    DmaBuf,
}

impl ExternalMemoryFdKind {
    fn to_raw(self) -> cuda_bindings::CUexternalMemoryHandleType {
        match self {
            Self::Opaque => {
                cuda_bindings::CUexternalMemoryHandleType_enum_CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD
            }
            Self::DmaBuf => {
                cuda_bindings::CUexternalMemoryHandleType_enum_CU_EXTERNAL_MEMORY_HANDLE_TYPE_DMABUF_FD
            }
        }
    }
}

/// An RAII wrapper around a `CUexternalMemory` handle.
///
/// Created via [`CudaContext::import_external_memory_fd`]. Destroyed via
/// `cuDestroyExternalMemory` on [`Drop`] -- see the module docs for the
/// required drop order relative to buffers mapped from it.
#[derive(Debug)]
pub struct ExternalMemory {
    handle: cuda_bindings::CUexternalMemory,
    ctx: Arc<CudaContext>,
}

/// # Safety
///
/// `CUexternalMemory` is not thread-local; mapping buffers from it is valid
/// from any thread once the owning context is bound.
unsafe impl Send for ExternalMemory {}
/// See [`Send`] impl.
unsafe impl Sync for ExternalMemory {}

impl Drop for ExternalMemory {
    fn drop(&mut self) {
        self.ctx.record_err(self.ctx.bind_to_thread());
        self.ctx
            .record_err(unsafe { cuda_bindings::cuDestroyExternalMemory(self.handle).result() });
    }
}

impl CudaContext {
    /// Imports a POSIX file descriptor as an external memory object
    /// (`cuImportExternalMemory`).
    ///
    /// `kind` selects which `CUexternalMemoryHandleType` `fd` is interpreted
    /// as. On success, ownership of `fd` transfers to the CUDA driver for
    /// both supported kinds -- do not close it yourself, and do not import
    /// the same fd twice. `size` is the size in bytes of the memory object
    /// being imported (e.g. the `VkDeviceSize` used to allocate the exported
    /// `VkDeviceMemory`). `dedicated` sets the `CUDA_EXTERNAL_MEMORY_DEDICATED`
    /// flag, which some handle types (not the fd-based ones) require; harmless
    /// to pass `false` for a Vulkan opaque-fd or dma-buf export unless the
    /// exporting side specifically asked for a dedicated allocation.
    pub fn import_external_memory_fd(
        self: &Arc<Self>,
        kind: ExternalMemoryFdKind,
        fd: RawFd,
        size: u64,
        dedicated: bool,
    ) -> Result<ExternalMemory, DriverError> {
        self.bind_to_thread()?;

        let mut desc: cuda_bindings::CUDA_EXTERNAL_MEMORY_HANDLE_DESC =
            unsafe { std::mem::zeroed() };
        desc.type_ = kind.to_raw();
        desc.handle.fd = fd;
        desc.size = size;
        desc.flags = if dedicated {
            cuda_bindings::CUDA_EXTERNAL_MEMORY_DEDICATED
        } else {
            0
        };

        let mut handle = MaybeUninit::uninit();
        let handle = unsafe {
            cuda_bindings::cuImportExternalMemory(handle.as_mut_ptr(), &desc).result()?;
            handle.assume_init()
        };
        Ok(ExternalMemory {
            handle,
            ctx: self.clone(),
        })
    }
}

impl ExternalMemory {
    /// Returns the raw `CUexternalMemory` handle.
    pub fn cu_external_memory(&self) -> cuda_bindings::CUexternalMemory {
        self.handle
    }

    /// Returns the owning [`CudaContext`].
    pub fn context(&self) -> &Arc<CudaContext> {
        &self.ctx
    }

    /// Maps `num_bytes` at byte `offset` within this external memory object
    /// as a [`DeviceBuffer<T>`] (`cuExternalMemoryGetMappedBuffer`).
    ///
    /// `offset` and `num_bytes` must be suitably aligned for the external API
    /// the memory came from (e.g. Vulkan's `VkMemoryRequirements::alignment`),
    /// and `num_bytes` must be a whole multiple of `size_of::<T>()`.
    /// Mapping overlapping ranges may or may not alias the same device
    /// pointer -- see `cuExternalMemoryGetMappedBuffer`'s documentation if you
    /// need overlapping views.
    ///
    /// The driver frees the returned pointer with `cuMemFree`, which is
    /// exactly [`DeviceBuffer`]'s synchronous-allocation drop path, so the
    /// result behaves like any other `DeviceBuffer` -- except it must be
    /// dropped before `self`; see the module docs.
    pub fn mapped_buffer<T: DeviceCopy>(
        &self,
        offset: u64,
        num_bytes: u64,
    ) -> Result<DeviceBuffer<T>, DriverError> {
        let len = mapped_len::<T>(num_bytes)?;
        self.ctx.bind_to_thread()?;

        let mut desc: cuda_bindings::CUDA_EXTERNAL_MEMORY_BUFFER_DESC =
            unsafe { std::mem::zeroed() };
        desc.offset = offset;
        desc.size = num_bytes;

        let mut dev_ptr = MaybeUninit::uninit();
        let dev_ptr = unsafe {
            cuda_bindings::cuExternalMemoryGetMappedBuffer(
                dev_ptr.as_mut_ptr(),
                self.handle,
                &desc,
            )
            .result()?;
            dev_ptr.assume_init()
        };

        // SAFETY: `dev_ptr` was just returned by `cuExternalMemoryGetMappedBuffer`,
        // which documents that it must be freed with `cuMemFree` -- exactly
        // `DeviceBuffer`'s synchronous-allocation contract -- and it covers
        // `len * size_of::<T>() == num_bytes` bytes in `self.ctx`.
        Ok(unsafe { DeviceBuffer::from_raw_parts(dev_ptr, len, self.ctx.clone()) })
    }
}

/// Converts a byte count into an element count for [`ExternalMemory::mapped_buffer`].
///
/// Rejects a zero-sized `T` (no meaningful element count) and a `num_bytes`
/// that is not a whole multiple of `size_of::<T>()`, mirroring
/// `device_buffer::allocation_size`'s error convention.
fn mapped_len<T>(num_bytes: u64) -> Result<usize, DriverError> {
    let elem_size = std::mem::size_of::<T>();
    if elem_size == 0 || !num_bytes.is_multiple_of(elem_size as u64) {
        return Err(DriverError(
            cuda_bindings::cudaError_enum_CUDA_ERROR_INVALID_VALUE,
        ));
    }
    usize::try_from(num_bytes / elem_size as u64)
        .map_err(|_| DriverError(cuda_bindings::cudaError_enum_CUDA_ERROR_INVALID_VALUE))
}
