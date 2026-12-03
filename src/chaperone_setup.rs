use openvr as vr;

/// Minimal `IVRChaperoneSetup` so overlay applications can start.
///
/// Room setup belongs to the OpenXR runtime, so there is nothing here for an
/// application to edit: xrizer keeps no working copy to commit, revert or
/// reload, and has no chaperone geometry of its own. What matters is that the
/// interface exists at all. wlx-overlay-s/wayvr asks for it unconditionally at
/// startup and unwraps the pointer, so a missing interface is a null deref
/// before the app has drawn anything.
///
/// The zero-pose getters answer with the identity, because that is what xrizer
/// actually applies - it passes poses through from the runtime's stage space
/// rather than holding a chaperone transform of its own. Returning a pose (any
/// pose) rather than failing keeps callers that unwrap on the way. The setters
/// are accepted and dropped, so an app's playspace dragging does nothing
/// instead of crashing.
#[derive(macros::InterfaceImpl, Default)]
#[interface = "IVRChaperoneSetup"]
#[versions(006, 005)]
pub struct ChaperoneSetup {
    vtables: Vtables,
}

impl vr::IVRChaperoneSetup006_Interface for ChaperoneSetup {
    fn CommitWorkingCopy(&self, _: vr::EChaperoneConfigFile) -> bool {
        crate::warn_unimplemented!("CommitWorkingCopy");
        false
    }
    fn RevertWorkingCopy(&self) {
        crate::warn_unimplemented!("RevertWorkingCopy");
    }
    fn ReloadFromDisk(&self, _: vr::EChaperoneConfigFile) {
        crate::warn_unimplemented!("ReloadFromDisk");
    }
    fn RoomSetupStarting(&self) {
        crate::warn_unimplemented!("RoomSetupStarting");
    }
    fn ShowWorkingSetPreview(&self) {
        crate::warn_unimplemented!("ShowWorkingSetPreview");
    }
    fn HideWorkingSetPreview(&self) {
        crate::warn_unimplemented!("HideWorkingSetPreview");
    }

    fn GetWorkingPlayAreaSize(&self, size_x: *mut f32, size_z: *mut f32) -> bool {
        crate::warn_unimplemented!("GetWorkingPlayAreaSize");
        write_if_non_null(size_x, 0.0);
        write_if_non_null(size_z, 0.0);
        false
    }
    fn SetWorkingPlayAreaSize(&self, _: f32, _: f32) {
        crate::warn_unimplemented!("SetWorkingPlayAreaSize");
    }
    fn GetWorkingPlayAreaRect(&self, rect: *mut vr::HmdQuad_t) -> bool {
        crate::warn_unimplemented!("GetWorkingPlayAreaRect");
        write_if_non_null(rect, Default::default());
        false
    }

    // No chaperone geometry: report zero quads rather than failing, so a caller
    // that sizes a buffer from this gets an empty one instead of an error it
    // may not check.
    fn GetWorkingCollisionBoundsInfo(&self, _: *mut vr::HmdQuad_t, count: *mut u32) -> bool {
        write_if_non_null(count, 0);
        true
    }
    fn GetLiveCollisionBoundsInfo(&self, _: *mut vr::HmdQuad_t, count: *mut u32) -> bool {
        write_if_non_null(count, 0);
        true
    }
    fn SetWorkingCollisionBoundsInfo(&self, _: *mut vr::HmdQuad_t, _: u32) {
        crate::warn_unimplemented!("SetWorkingCollisionBoundsInfo");
    }
    fn SetWorkingPerimeter(&self, _: *mut vr::HmdVector2_t, _: u32) {
        crate::warn_unimplemented!("SetWorkingPerimeter");
    }

    fn GetWorkingSeatedZeroPoseToRawTrackingPose(&self, pose: *mut vr::HmdMatrix34_t) -> bool {
        write_if_non_null(pose, IDENTITY);
        true
    }
    fn GetWorkingStandingZeroPoseToRawTrackingPose(&self, pose: *mut vr::HmdMatrix34_t) -> bool {
        write_if_non_null(pose, IDENTITY);
        true
    }
    fn GetLiveSeatedZeroPoseToRawTrackingPose(&self, pose: *mut vr::HmdMatrix34_t) -> bool {
        write_if_non_null(pose, IDENTITY);
        true
    }
    fn SetWorkingSeatedZeroPoseToRawTrackingPose(&self, _: *const vr::HmdMatrix34_t) {
        crate::warn_unimplemented!("SetWorkingSeatedZeroPoseToRawTrackingPose");
    }
    fn SetWorkingStandingZeroPoseToRawTrackingPose(&self, _: *const vr::HmdMatrix34_t) {
        crate::warn_unimplemented!("SetWorkingStandingZeroPoseToRawTrackingPose");
    }

    fn ExportLiveToBuffer(&self, _: *mut std::ffi::c_char, len: *mut u32) -> bool {
        crate::warn_unimplemented!("ExportLiveToBuffer");
        write_if_non_null(len, 0);
        false
    }
    fn ImportFromBufferToWorking(&self, _: *const std::ffi::c_char, _: u32) -> bool {
        crate::warn_unimplemented!("ImportFromBufferToWorking");
        false
    }
}

/// Present in 005 and dropped in 006. Same story: no geometry to report.
impl vr::IVRChaperoneSetup005On006 for ChaperoneSetup {
    fn SetWorkingCollisionBoundsTagsInfo(&self, _: *mut u8, _: u32) {
        crate::warn_unimplemented!("SetWorkingCollisionBoundsTagsInfo");
    }
    fn GetLiveCollisionBoundsTagsInfo(&self, _: *mut u8, count: *mut u32) -> bool {
        write_if_non_null(count, 0);
        true
    }
    fn SetWorkingPhysicalBoundsInfo(&self, _: *mut vr::HmdQuad_t, _: u32) -> bool {
        crate::warn_unimplemented!("SetWorkingPhysicalBoundsInfo");
        false
    }
    fn GetLivePhysicalBoundsInfo(&self, _: *mut vr::HmdQuad_t, count: *mut u32) -> bool {
        write_if_non_null(count, 0);
        true
    }
}

/// xrizer applies no chaperone transform, so every pose this interface reports
/// is the identity.
const IDENTITY: vr::HmdMatrix34_t = vr::HmdMatrix34_t {
    m: [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ],
};

fn write_if_non_null<T>(ptr: *mut T, value: T) {
    if !ptr.is_null() {
        unsafe { ptr.write(value) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use openvr::InterfaceImpl;

    /// wlx-overlay-s/wayvr asks for _006 and unwraps the pointer, so dropping
    /// this interface from the registry is a null deref in the application, not
    /// a warning in our log.
    #[test]
    fn exposes_the_versions_overlay_apps_ask_for() {
        let versions = ChaperoneSetup::supported_versions();
        assert!(versions.contains(&c"IVRChaperoneSetup_006"), "{versions:?}");
        assert!(versions.contains(&c"IVRChaperoneSetup_005"), "{versions:?}");
    }

    /// An app that reads the standing origin every frame must get a usable
    /// matrix back, not an untouched buffer.
    #[test]
    fn zero_poses_report_the_identity() {
        use openvr::IVRChaperoneSetup006_Interface;

        let setup = ChaperoneSetup::default();
        let mut pose = vr::HmdMatrix34_t { m: [[9.0; 4]; 3] };
        assert!(setup.GetWorkingStandingZeroPoseToRawTrackingPose(&mut pose));
        assert_eq!(pose.m, IDENTITY.m);
    }

    /// Null out-pointers are legal in OpenVR when the caller only wants the
    /// return value.
    #[test]
    fn null_out_pointers_are_tolerated() {
        use openvr::IVRChaperoneSetup006_Interface;

        let setup = ChaperoneSetup::default();
        assert!(setup.GetLiveCollisionBoundsInfo(std::ptr::null_mut(), std::ptr::null_mut()));
        assert!(!setup.GetWorkingPlayAreaSize(std::ptr::null_mut(), std::ptr::null_mut()));
    }
}
