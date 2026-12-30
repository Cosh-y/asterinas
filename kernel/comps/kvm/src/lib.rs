// SPDX-License-Identifier: MPL-2.0

//! KVM-compatible virtualization support.

#![no_std]
#![deny(unsafe_code)]
#![cfg(target_arch = "x86_64")]

extern crate alloc;
#[macro_use]
extern crate ostd_pod;

macro_rules! __log_prefix {
    () => {
        "kvm: "
    };
}

#[cfg_attr(target_arch = "x86_64", path = "arch/x86/mod.rs")]
mod arch;

mod device;
mod ioctl;
mod run_page;
mod vcpu;
mod vcpu_file;
mod vm;
mod vm_file;
mod vm_memory;

use alloc::sync::Arc;

use aster_core::{device::registry::char, prelude::Result};
use component::{ComponentInitError, init_component};

#[init_component(process)]
fn init() -> Result<(), ComponentInitError> {
    char::register(Arc::new(device::KvmDevice::default())).expect("failed to register /dev/kvm");
    Ok(())
}
