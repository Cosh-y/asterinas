// SPDX-License-Identifier: MPL-2.0

use aster_core::{dispatch_ioctl, prelude::*, util::ioctl::RawIoctl};

use super::{
    cpuid::supported_cpuid,
    ioctl::{GetSupportedCpuid, KvmCpuid2, write_trailing_array},
};

pub(crate) fn ioctl(raw_ioctl: RawIoctl) -> Result<i32> {
    dispatch_ioctl!(match raw_ioctl {
        cmd @ GetSupportedCpuid => {
            let mut header = cmd.read()?;
            let entries = supported_cpuid();

            if (header.nent as usize) < entries.len() {
                return Err(errno!(E2BIG));
            }

            write_trailing_array(raw_ioctl, size_of::<KvmCpuid2>(), &entries)?;
            header.nent = entries.len() as u32;
            cmd.write(&header)?;
            Ok(0)
        }
        _ => Err(errno!(ENOTTY, "unsupported KVM ioctl")),
    })
}
