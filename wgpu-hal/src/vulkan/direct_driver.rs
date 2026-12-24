//! Vulkan drivers the embedder opens itself, handed to the loader through
//! `VK_LUNARG_direct_driver_loading` in exclusive mode.
//!
//! The loader normally opens every installed driver (ICD) before the
//! application has chosen a device: the first
//! `vkEnumerateInstanceExtensionProperties` or `vkCreateInstance` loads and
//! negotiates with each one. Some drivers power up their GPU while they do, so
//! an application that renders on one GPU still wakes the other. With
//! [`DirectDrivers`], the instance sees only the drivers the embedder named:
//! no other driver is loaded, and wgpu asks the named drivers, not the loader,
//! which instance extensions exist.

use alloc::{string::String, vec::Vec};
use core::ffi::{c_char, CStr};
use std::ffi::OsStr;

use ash::vk;

/// The loader-driver interface version that direct driver loading requires.
const DIRECT_LOADING_INTERFACE_VERSION: u32 = 7;

type NegotiateFn = unsafe extern "system" fn(*mut u32) -> vk::Result;

/// One opened Vulkan driver library.
pub struct DirectDriver {
    get_instance_proc_addr: vk::PFN_vkGetInstanceProcAddr,
    /// Owns the code `get_instance_proc_addr` points into. Dropped only after
    /// every Vulkan object made through it: [`super::InstanceShared`] holds it.
    _library: libloading::Library,
}

impl core::fmt::Debug for DirectDriver {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("DirectDriver").finish_non_exhaustive()
    }
}

impl DirectDriver {
    /// Open the driver library at `path` and negotiate interface version 7
    /// with it, which direct loading requires.
    ///
    /// # Safety
    ///
    /// `path` must name a Vulkan driver (the `library_path` of an ICD
    /// manifest). Loading it runs its initialisers, and its
    /// `vk_icdNegotiateLoaderICDInterfaceVersion` and
    /// `vk_icdGetInstanceProcAddr` exports are called as the loader-driver
    /// interface defines them.
    pub unsafe fn open(path: &OsStr) -> Result<Self, crate::InstanceError> {
        let library = unsafe { libloading::Library::new(path) }.map_err(|e| {
            crate::InstanceError::with_source(String::from("cannot open Vulkan driver"), e)
        })?;
        let get_instance_proc_addr = *unsafe {
            library.get::<vk::PFN_vkGetInstanceProcAddr>(b"vk_icdGetInstanceProcAddr\0")
        }
        .map_err(|e| {
            crate::InstanceError::with_source(
                String::from("Vulkan driver exports no vk_icdGetInstanceProcAddr"),
                e,
            )
        })?;
        let negotiate =
            *unsafe { library.get::<NegotiateFn>(b"vk_icdNegotiateLoaderICDInterfaceVersion\0") }
                .map_err(|e| {
                crate::InstanceError::with_source(
                    String::from("Vulkan driver predates interface version 7"),
                    e,
                )
            })?;
        let mut version = DIRECT_LOADING_INTERFACE_VERSION;
        let negotiated = unsafe { negotiate(&mut version) };
        if negotiated != vk::Result::SUCCESS || version < DIRECT_LOADING_INTERFACE_VERSION {
            return Err(crate::InstanceError::new(alloc::format!(
                "Vulkan driver negotiated interface version {version} ({negotiated:?}); \
                 direct loading needs {DIRECT_LOADING_INTERFACE_VERSION}"
            )));
        }
        Ok(Self {
            get_instance_proc_addr,
            _library: library,
        })
    }

    /// The instance extensions this driver implements.
    fn instance_extensions(&self) -> Result<Vec<vk::ExtensionProperties>, crate::InstanceError> {
        let name: &CStr = c"vkEnumerateInstanceExtensionProperties";
        let raw = unsafe {
            (self.get_instance_proc_addr)(vk::Instance::null(), name.as_ptr().cast::<c_char>())
        }
        .ok_or_else(|| {
            crate::InstanceError::new(String::from(
                "Vulkan driver has no vkEnumerateInstanceExtensionProperties",
            ))
        })?;
        // SAFETY: the loader-driver interface returns this command's pointer
        // for this name.
        let enumerate: vk::PFN_vkEnumerateInstanceExtensionProperties =
            unsafe { core::mem::transmute(raw) };
        let read = |count: &mut u32, data: *mut vk::ExtensionProperties| unsafe {
            enumerate(core::ptr::null(), count, data)
        };
        let mut count = 0;
        loop {
            read(&mut count, core::ptr::null_mut())
                .result()
                .map_err(enumerate_error)?;
            let mut extensions = Vec::with_capacity(count as usize);
            match read(&mut count, extensions.as_mut_ptr()) {
                vk::Result::SUCCESS => {
                    // SAFETY: the driver wrote `count` elements.
                    unsafe { extensions.set_len(count as usize) };
                    return Ok(extensions);
                }
                vk::Result::INCOMPLETE => continue,
                other => return Err(enumerate_error(other)),
            }
        }
    }
}

fn enumerate_error(result: vk::Result) -> crate::InstanceError {
    crate::InstanceError::with_source(
        String::from("Vulkan driver's vkEnumerateInstanceExtensionProperties failed"),
        result,
    )
}

/// The only drivers an instance may load. Never empty.
#[derive(Debug)]
pub struct DirectDrivers {
    drivers: Vec<DirectDriver>,
}

impl DirectDrivers {
    pub fn new(first: DirectDriver, rest: impl IntoIterator<Item = DirectDriver>) -> Self {
        let mut drivers = Vec::from([first]);
        drivers.extend(rest);
        Self { drivers }
    }


    /// Instance extensions the instance can enable: the drivers' own and the
    /// ones the loader implements itself, which it reports beside them.
    pub(super) fn available_extensions(
        &self,
    ) -> Result<Vec<vk::ExtensionProperties>, crate::InstanceError> {
        let mut available = Vec::new();
        for driver in &self.drivers {
            for extension in driver.instance_extensions()? {
                let name = extension.extension_name_as_c_str();
                if !available
                    .iter()
                    .any(|known: &vk::ExtensionProperties| known.extension_name_as_c_str() == name)
                {
                    available.push(extension);
                }
            }
        }
        for name in LOADER_INSTANCE_EXTENSIONS {
            if !available
                .iter()
                .any(|known| known.extension_name_as_c_str() == Ok(*name))
            {
                let mut extension = vk::ExtensionProperties::default();
                // `extension_name` keeps its trailing NUL: names are far
                // shorter than VK_MAX_EXTENSION_NAME_SIZE.
                for (slot, byte) in extension.extension_name.iter_mut().zip(name.to_bytes()) {
                    *slot = *byte as c_char;
                }
                available.push(extension);
            }
        }
        Ok(available)
    }

    pub(super) fn loading_infos(&self) -> Vec<vk::DirectDriverLoadingInfoLUNARG<'_>> {
        self.drivers
            .iter()
            .map(|driver| {
                vk::DirectDriverLoadingInfoLUNARG::default()
                    .pfn_get_instance_proc_addr(Some(driver.get_instance_proc_addr))
            })
            .collect()
    }
}

/// Extensions the Vulkan loader implements and reports beside the drivers'
/// (`loader_get_icd_loader_instance_extensions` in Vulkan-Loader's
/// `loader/loader.c`).
const LOADER_INSTANCE_EXTENSIONS: &[&CStr] = &[
    ash::ext::debug_report::NAME,
    ash::ext::debug_utils::NAME,
    ash::khr::portability_enumeration::NAME,
    ash::lunarg::direct_driver_loading::NAME,
];
