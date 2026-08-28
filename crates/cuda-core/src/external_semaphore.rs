/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Importing externally allocated synchronization objects
//! (`cuImportExternalSemaphore`).
//!
//! [`ExternalSemaphore`] wraps a `CUexternalSemaphore` handle imported from a
//! POSIX file descriptor exported by another API -- typically a Vulkan
//! `VkSemaphore` exported with `VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT`
//! (binary) or `VK_SEMAPHORE_TYPE_TIMELINE` (timeline). Signal and wait
//! operations are enqueued on a [`CudaStream`] via
//! `cuSignalExternalSemaphoresAsync` / `cuWaitExternalSemaphoresAsync`, which
//! is how CUDA work hands off to and picks up after another API's queue
//! without a host round-trip -- e.g. waiting for a Vulkan render pass to
//! finish writing a buffer before a CUDA kernel reads it, then signaling a
//! semaphore Vulkan waits on before presenting.
//!
//! As with [`crate::external_memory`], only the POSIX file-descriptor handle
//! types are exposed here ([`ExternalSemaphoreFdKind::Opaque`],
//! [`ExternalSemaphoreFdKind::Timeline`]). The Windows NT-handle, D3D11/D3D12
//! fence, D3D11 keyed-mutex, and `NVSCISYNC` types are platform-specific and
//! out of scope; use [`cuda_bindings::cuImportExternalSemaphore`] directly for
//! those.

use crate::context::CudaContext;
use crate::error::{DriverError, IntoResult};
use crate::stream::CudaStream;
use std::os::fd::RawFd;
use std::sync::Arc;

/// Which external API produced the file descriptor being imported, mapped to
/// a `CUexternalSemaphoreHandleType`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExternalSemaphoreFdKind {
    /// An opaque POSIX file descriptor referencing a binary semaphore
    /// (`CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD`) -- e.g. Vulkan's
    /// `VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT` on a binary
    /// `VkSemaphore`. Use [`ExternalSemaphore::signal`] and
    /// [`ExternalSemaphore::wait`]: the fence value is not meaningful for
    /// this kind.
    Opaque,
    /// A POSIX file descriptor referencing a timeline semaphore
    /// (`CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_TIMELINE_SEMAPHORE_FD`) -- e.g. a
    /// Vulkan `VK_SEMAPHORE_TYPE_TIMELINE` semaphore. Use
    /// [`ExternalSemaphore::signal_with_value`] and
    /// [`ExternalSemaphore::wait_for_value`], which set/compare the fence
    /// value.
    Timeline,
}

impl ExternalSemaphoreFdKind {
    fn to_raw(self) -> cuda_bindings::CUexternalSemaphoreHandleType {
        match self {
            Self::Opaque => {
                cuda_bindings::CUexternalSemaphoreHandleType_enum_CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD
            }
            Self::Timeline => {
                cuda_bindings::CUexternalSemaphoreHandleType_enum_CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_TIMELINE_SEMAPHORE_FD
            }
        }
    }
}

/// An RAII wrapper around a `CUexternalSemaphore` handle.
///
/// Created via [`CudaContext::import_external_semaphore_fd`]. Destroyed via
/// `cuDestroyExternalSemaphore` on [`Drop`]. The driver requires every
/// outstanding signal or wait on the semaphore to have completed before it is
/// destroyed -- synchronize the stream(s) it was used on first.
#[derive(Debug)]
pub struct ExternalSemaphore {
    handle: cuda_bindings::CUexternalSemaphore,
    ctx: Arc<CudaContext>,
}

/// # Safety
///
/// `CUexternalSemaphore` is not thread-local; signaling and waiting are valid
/// from any thread once the owning context is bound.
unsafe impl Send for ExternalSemaphore {}
/// See [`Send`] impl.
unsafe impl Sync for ExternalSemaphore {}

impl Drop for ExternalSemaphore {
    fn drop(&mut self) {
        self.ctx.record_err(self.ctx.bind_to_thread());
        self.ctx
            .record_err(unsafe { cuda_bindings::cuDestroyExternalSemaphore(self.handle).result() });
    }
}

impl CudaContext {
    /// Imports a POSIX file descriptor as an external semaphore object
    /// (`cuImportExternalSemaphore`).
    ///
    /// `kind` selects which `CUexternalSemaphoreHandleType` `fd` is
    /// interpreted as, and which signal/wait methods apply -- see
    /// [`ExternalSemaphoreFdKind`]. On success, ownership of `fd` transfers
    /// to the CUDA driver -- do not close it yourself, and do not import the
    /// same fd twice.
    pub fn import_external_semaphore_fd(
        self: &Arc<Self>,
        kind: ExternalSemaphoreFdKind,
        fd: RawFd,
    ) -> Result<ExternalSemaphore, DriverError> {
        self.bind_to_thread()?;

        let mut desc: cuda_bindings::CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC =
            unsafe { std::mem::zeroed() };
        desc.type_ = kind.to_raw();
        desc.handle.fd = fd;

        let mut handle = std::mem::MaybeUninit::uninit();
        let handle = unsafe {
            cuda_bindings::cuImportExternalSemaphore(handle.as_mut_ptr(), &desc).result()?;
            handle.assume_init()
        };
        Ok(ExternalSemaphore {
            handle,
            ctx: self.clone(),
        })
    }
}

impl ExternalSemaphore {
    /// Returns the raw `CUexternalSemaphore` handle.
    pub fn cu_external_semaphore(&self) -> cuda_bindings::CUexternalSemaphore {
        self.handle
    }

    /// Returns the owning [`CudaContext`].
    pub fn context(&self) -> &Arc<CudaContext> {
        &self.ctx
    }

    /// Enqueues a signal operation on `stream` for a binary semaphore
    /// (imported as [`ExternalSemaphoreFdKind::Opaque`]).
    ///
    /// Sets the semaphore to the signaled state once all prior work on
    /// `stream` completes. Equivalent to [`Self::signal_with_value`] with a
    /// fence value of `0`, which the driver ignores for this handle type.
    pub fn signal(&self, stream: &CudaStream) -> Result<(), DriverError> {
        self.signal_with_value(0, stream)
    }

    /// Enqueues a signal operation on `stream` for a timeline semaphore
    /// (imported as [`ExternalSemaphoreFdKind::Timeline`]), setting its fence
    /// to `fence_value` once all prior work on `stream` completes.
    ///
    /// For a binary semaphore, `fence_value` is ignored by the driver; use
    /// [`Self::signal`] for that case instead.
    pub fn signal_with_value(
        &self,
        fence_value: u64,
        stream: &CudaStream,
    ) -> Result<(), DriverError> {
        self.ctx.bind_to_thread()?;
        let mut params: cuda_bindings::CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS =
            unsafe { std::mem::zeroed() };
        params.params.fence.value = fence_value;
        unsafe {
            cuda_bindings::cuSignalExternalSemaphoresAsync(
                &self.handle,
                &params,
                1,
                stream.cu_stream(),
            )
        }
        .result()
    }

    /// Enqueues a wait operation on `stream` for a binary semaphore
    /// (imported as [`ExternalSemaphoreFdKind::Opaque`]).
    ///
    /// Blocks subsequent work on `stream` until the semaphore reaches the
    /// signaled state, then resets it to unsignaled -- so each signal pairs
    /// with exactly one wait. Equivalent to [`Self::wait_for_value`] with a
    /// fence value of `0`, which the driver ignores for this handle type.
    pub fn wait(&self, stream: &CudaStream) -> Result<(), DriverError> {
        self.wait_for_value(0, stream)
    }

    /// Enqueues a wait operation on `stream` for a timeline semaphore
    /// (imported as [`ExternalSemaphoreFdKind::Timeline`]).
    ///
    /// Blocks subsequent work on `stream` until the semaphore's value is
    /// greater than or equal to `fence_value`.
    ///
    /// For a binary semaphore, `fence_value` is ignored by the driver; use
    /// [`Self::wait`] for that case instead.
    pub fn wait_for_value(&self, fence_value: u64, stream: &CudaStream) -> Result<(), DriverError> {
        self.ctx.bind_to_thread()?;
        let mut params: cuda_bindings::CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS =
            unsafe { std::mem::zeroed() };
        params.params.fence.value = fence_value;
        unsafe {
            cuda_bindings::cuWaitExternalSemaphoresAsync(
                &self.handle,
                &params,
                1,
                stream.cu_stream(),
            )
        }
        .result()
    }
}
