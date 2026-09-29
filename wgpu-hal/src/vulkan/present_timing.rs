//! Minimal VK_EXT_present_timing / VK_KHR_present_id2 presentation seam.
//! ABI follows Vulkan-Headers vulkan_core.h. The remaining extension queries
//! belong to the caller, as with the existing GOOGLE display-timing seam.

use ash::vk;
use core::ffi::c_void;

/// Timing observation for exactly the next native swapchain presentation.
#[derive(Clone, Copy, Debug)]
pub struct PresentTimingRequest {
    /// Nonzero ID, increasing within this swapchain.
    pub present_id: u64,
    /// A domain ID returned for this swapchain by the timing extension.
    pub time_domain_id: u64,
    /// Supported VkPresentStageFlagsEXT stages to observe.
    pub stages: u32,
}

#[repr(C)]
struct TimingInfo {
    s_type: vk::StructureType,
    p_next: *const c_void,
    flags: u32,
    target_time: u64,
    time_domain_id: u64,
    present_stage_queries: u32,
    target_time_domain_present_stage: u32,
}

#[repr(C)]
struct TimingsInfo {
    s_type: vk::StructureType,
    p_next: *const c_void,
    swapchain_count: u32,
    p_timing_infos: *const TimingInfo,
}

#[repr(C)]
struct PresentId2 {
    s_type: vk::StructureType,
    p_next: *const c_void,
    swapchain_count: u32,
    p_present_ids: *const u64,
}

/// Keep every pointee alive and stationary until the actual queue call returns.
/// There is one swapchain in HAL's native presentation path. No target time is
/// requested: this observes presentation and does not alter pacing.
pub(super) fn with_present_timing<R>(
    request: Option<PresentTimingRequest>,
    info: &vk::PresentInfoKHR<'_>,
    submit: impl FnOnce(&vk::PresentInfoKHR<'_>) -> R,
) -> R {
    let Some(request) = request else {
        return submit(info);
    };
    let timing = TimingInfo {
        s_type: vk::StructureType::from_raw(1000208004),
        p_next: core::ptr::null(),
        flags: 0,
        target_time: 0,
        time_domain_id: request.time_domain_id,
        present_stage_queries: request.stages,
        target_time_domain_present_stage: 0,
    };
    let timings = TimingsInfo {
        s_type: vk::StructureType::from_raw(1000208003),
        p_next: info.p_next,
        swapchain_count: 1,
        p_timing_infos: &timing,
    };
    let ids = PresentId2 {
        s_type: vk::StructureType::from_raw(1000479001),
        p_next: core::ptr::from_ref(&timings).cast(),
        swapchain_count: 1,
        p_present_ids: &request.present_id,
    };
    let mut info = *info;
    info.p_next = core::ptr::from_ref(&ids).cast();
    submit(&info)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timing_and_id_extend_the_existing_chain_for_one_submission() {
        let existing = vk::PresentTimesInfoGOOGLE::default();
        let mut info = vk::PresentInfoKHR::default();
        info.p_next = core::ptr::from_ref(&existing).cast();
        with_present_timing(
            Some(PresentTimingRequest {
                present_id: 73,
                time_domain_id: 9,
                stages: 4,
            }),
            &info,
            |present| {
                // SAFETY: with_present_timing owns these exact C structures for
                // this closure's duration; the test never retains their pointers.
                unsafe {
                    let ids = &*present.p_next.cast::<PresentId2>();
                    assert_eq!(ids.s_type.as_raw(), 1000479001);
                    assert_eq!(ids.swapchain_count, 1);
                    assert_eq!(*ids.p_present_ids, 73);
                    let timings = &*ids.p_next.cast::<TimingsInfo>();
                    assert_eq!(timings.s_type.as_raw(), 1000208003);
                    assert_eq!(timings.p_next, info.p_next);
                    assert_eq!(timings.swapchain_count, 1);
                    let timing = &*timings.p_timing_infos;
                    assert_eq!(timing.s_type.as_raw(), 1000208004);
                    assert_eq!(
                        (timing.time_domain_id, timing.present_stage_queries),
                        (9, 4)
                    );
                    assert_eq!((timing.flags, timing.target_time), (0, 0));
                    assert!(timing.p_next.is_null());
                }
            },
        );
        assert_eq!(info.p_next, core::ptr::from_ref(&existing).cast());
        with_present_timing(None, &info, |present| {
            assert_eq!(present.p_next, info.p_next)
        });
    }
}
