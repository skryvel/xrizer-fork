use openvr as vr;
use std::ffi::c_char;

use log::info;
use std::process::Command;

#[derive(Default, macros::InterfaceImpl)]
#[interface = "IVRApplications"]
#[versions(008, 007, 006, 005, 004, 003, 002)]
pub struct Applications {
    vtables: Vtables,
}

/// xrizer runs no application database: there is nothing to install, launch or
/// auto-start, because whatever the user started is already the only process in
/// the session.
///
/// Every entry here still has to answer. These are C vtable slots, so a `todo!`
/// panics across the FFI boundary and takes the calling application with it -
/// wlx-overlay-s hits `SetApplicationAutoLaunch` on its very first run, before
/// it has drawn anything. Bookkeeping calls therefore report success and do
/// nothing, queries report "no such application", and the calls that would
/// actually launch something report a real failure rather than a success the
/// caller would then wait on forever.
impl vr::IVRApplications008_Interface for Applications {
    fn GetCurrentSceneProcessId(&self) -> u32 {
        crate::warn_unimplemented!("GetCurrentSceneProcessId");
        0
    }
    fn LaunchInternalProcess(
        &self,
        binary_path: *const c_char,
        arguments: *const c_char,
        working_directory: *const c_char,
    ) -> vr::EVRApplicationError {
        crate::warn_unimplemented!("LaunchInternalProcess");

        if binary_path.is_null() || arguments.is_null() || working_directory.is_null() {
            return vr::EVRApplicationError::InvalidParameter;
        }

        let binary_path = unsafe { std::ffi::CStr::from_ptr(binary_path) }
            .to_str()
            .unwrap_or("")
            .to_owned();
        let arguments = unsafe { std::ffi::CStr::from_ptr(arguments) }
            .to_str()
            .unwrap_or("")
            .to_owned();
        let working_directory = unsafe { std::ffi::CStr::from_ptr(working_directory) }
            .to_str()
            .unwrap_or("")
            .to_owned();

        info!(
            "LaunchInternalProcess called: {:?}, ARGS: {:?}, WD: {:?}",
            binary_path, arguments, working_directory
        );

        let process = Command::new(binary_path)
            .args(arguments.split_whitespace())
            .current_dir(working_directory)
            .spawn();

        match process {
            Ok(_) => vr::EVRApplicationError::None,
            Err(e) => {
                info!("Failed to launch internal process: {}", e);
                vr::EVRApplicationError::LaunchFailed
            }
        }
    }
    fn GetSceneApplicationStateNameFromEnum(
        &self,
        state: vr::EVRSceneApplicationState,
    ) -> *const c_char {
        // Callers print this straight out of an error path, so it must be a
        // real string even though the state itself is a stub.
        match state {
            vr::EVRSceneApplicationState::None => c"None".as_ptr(),
            vr::EVRSceneApplicationState::Starting => c"Starting".as_ptr(),
            vr::EVRSceneApplicationState::Quitting => c"Quitting".as_ptr(),
            vr::EVRSceneApplicationState::Running => c"Running".as_ptr(),
            vr::EVRSceneApplicationState::Waiting => c"Waiting".as_ptr(),
        }
    }
    fn PerformApplicationPrelaunchCheck(&self, _: *const c_char) -> vr::EVRApplicationError {
        crate::warn_unimplemented!("PerformApplicationPrelaunchCheck");
        vr::EVRApplicationError::None
    }
    fn GetSceneApplicationState(&self) -> vr::EVRSceneApplicationState {
        crate::warn_unimplemented!("GetSceneApplicationState");
        vr::EVRSceneApplicationState::Running
    }
    fn GetStartingApplication(&self, buf: *mut c_char, len: u32) -> vr::EVRApplicationError {
        crate::warn_unimplemented!("GetStartingApplication");
        write_empty(buf, len);
        vr::EVRApplicationError::NoApplication
    }
    fn GetApplicationLaunchArguments(&self, _: u32, buf: *mut c_char, len: u32) -> u32 {
        crate::warn_unimplemented!("GetApplicationLaunchArguments");
        write_empty(buf, len);
        0
    }
    fn GetApplicationsThatSupportMimeType(
        &self,
        _: *const c_char,
        buf: *mut c_char,
        len: u32,
    ) -> u32 {
        crate::warn_unimplemented!("GetApplicationsThatSupportMimeType");
        write_empty(buf, len);
        0
    }
    fn GetApplicationSupportedMimeTypes(
        &self,
        _: *const c_char,
        buf: *mut c_char,
        len: u32,
    ) -> bool {
        crate::warn_unimplemented!("GetApplicationSupportedMimeTypes");
        write_empty(buf, len);
        false
    }
    fn GetDefaultApplicationForMimeType(
        &self,
        _: *const c_char,
        buf: *mut c_char,
        len: u32,
    ) -> bool {
        crate::warn_unimplemented!("GetDefaultApplicationForMimeType");
        write_empty(buf, len);
        false
    }
    fn SetDefaultApplicationForMimeType(
        &self,
        _: *const c_char,
        _: *const c_char,
    ) -> vr::EVRApplicationError {
        crate::warn_unimplemented!("SetDefaultApplicationForMimeType");
        vr::EVRApplicationError::None
    }
    fn GetApplicationAutoLaunch(&self, _: *const c_char) -> bool {
        crate::warn_unimplemented!("GetApplicationAutoLaunch");
        false
    }
    /// Reports success without recording anything.
    ///
    /// There is no session for an application to auto-start into, so there is
    /// nothing to store. Failing here would be worse than lying: wlx-overlay-s
    /// treats a non-None return as fatal and aborts before its first frame.
    fn SetApplicationAutoLaunch(&self, _: *const c_char, _: bool) -> vr::EVRApplicationError {
        crate::warn_unimplemented!("SetApplicationAutoLaunch");
        vr::EVRApplicationError::None
    }
    fn GetApplicationPropertyUint64(
        &self,
        _: *const c_char,
        _: vr::EVRApplicationProperty,
        error: *mut vr::EVRApplicationError,
    ) -> u64 {
        crate::warn_unimplemented!("GetApplicationPropertyUint64");
        write_error(error, vr::EVRApplicationError::UnknownApplication);
        0
    }
    fn GetApplicationPropertyBool(
        &self,
        _: *const c_char,
        _: vr::EVRApplicationProperty,
        error: *mut vr::EVRApplicationError,
    ) -> bool {
        crate::warn_unimplemented!("GetApplicationPropertyBool");
        write_error(error, vr::EVRApplicationError::UnknownApplication);
        false
    }
    fn GetApplicationPropertyString(
        &self,
        _: *const c_char,
        _: vr::EVRApplicationProperty,
        buf: *mut c_char,
        len: u32,
        error: *mut vr::EVRApplicationError,
    ) -> u32 {
        crate::warn_unimplemented!("GetApplicationPropertyString");
        write_empty(buf, len);
        write_error(error, vr::EVRApplicationError::UnknownApplication);
        0
    }
    /// Applications call this to describe an error they just got back, so it
    /// runs on exactly the paths where a panic is least welcome.
    fn GetApplicationsErrorNameFromEnum(&self, error: vr::EVRApplicationError) -> *const c_char {
        use vr::EVRApplicationError::*;
        match error {
            None => c"None".as_ptr(),
            AppKeyAlreadyExists => c"AppKeyAlreadyExists".as_ptr(),
            NoManifest => c"NoManifest".as_ptr(),
            NoApplication => c"NoApplication".as_ptr(),
            InvalidIndex => c"InvalidIndex".as_ptr(),
            UnknownApplication => c"UnknownApplication".as_ptr(),
            IPCFailed => c"IPCFailed".as_ptr(),
            ApplicationAlreadyRunning => c"ApplicationAlreadyRunning".as_ptr(),
            InvalidManifest => c"InvalidManifest".as_ptr(),
            InvalidApplication => c"InvalidApplication".as_ptr(),
            LaunchFailed => c"LaunchFailed".as_ptr(),
            ApplicationAlreadyStarting => c"ApplicationAlreadyStarting".as_ptr(),
            LaunchInProgress => c"LaunchInProgress".as_ptr(),
            OldApplicationQuitting => c"OldApplicationQuitting".as_ptr(),
            TransitionAborted => c"TransitionAborted".as_ptr(),
            IsTemplate => c"IsTemplate".as_ptr(),
            SteamVRIsExiting => c"SteamVRIsExiting".as_ptr(),
            WaitingForChaperone => c"WaitingForChaperone".as_ptr(),
            _ => c"UnknownError".as_ptr(),
        }
    }
    fn GetApplicationProcessId(&self, _: *const c_char) -> u32 {
        crate::warn_unimplemented!("GetApplicationProcessId");
        0
    }
    fn IdentifyApplication(&self, _: u32, _: *const c_char) -> vr::EVRApplicationError {
        crate::warn_unimplemented!("IdentifyApplication");
        vr::EVRApplicationError::None
    }
    fn CancelApplicationLaunch(&self, _: *const c_char) -> bool {
        crate::warn_unimplemented!("CancelApplicationLaunch");
        false
    }
    fn LaunchDashboardOverlay(&self, _: *const c_char) -> vr::EVRApplicationError {
        crate::warn_unimplemented!("LaunchDashboardOverlay");
        vr::EVRApplicationError::LaunchFailed
    }
    fn LaunchApplicationFromMimeType(
        &self,
        _: *const c_char,
        _: *const c_char,
    ) -> vr::EVRApplicationError {
        crate::warn_unimplemented!("LaunchApplicationFromMimeType");
        vr::EVRApplicationError::LaunchFailed
    }
    fn LaunchTemplateApplication(
        &self,
        _: *const c_char,
        _: *const c_char,
        _: *const vr::AppOverrideKeys_t,
        _: u32,
    ) -> vr::EVRApplicationError {
        crate::warn_unimplemented!("LaunchTemplateApplication");
        vr::EVRApplicationError::LaunchFailed
    }
    fn LaunchApplication(&self, _: *const c_char) -> vr::EVRApplicationError {
        crate::warn_unimplemented!("LaunchApplication");
        vr::EVRApplicationError::LaunchFailed
    }
    fn GetApplicationKeyByProcessId(
        &self,
        _: u32,
        buf: *mut c_char,
        len: u32,
    ) -> vr::EVRApplicationError {
        crate::warn_unimplemented!("GetApplicationKeyByProcessId");
        write_empty(buf, len);
        vr::EVRApplicationError::UnknownApplication
    }
    fn GetApplicationKeyByIndex(
        &self,
        _: u32,
        buf: *mut c_char,
        len: u32,
    ) -> vr::EVRApplicationError {
        crate::warn_unimplemented!("GetApplicationKeyByIndex");
        write_empty(buf, len);
        vr::EVRApplicationError::InvalidIndex
    }
    fn GetApplicationCount(&self) -> u32 {
        crate::warn_unimplemented!("GetApplicationCount");
        0
    }
    fn IsApplicationInstalled(&self, _: *const c_char) -> bool {
        crate::warn_unimplemented!("IsApplicationInstalled");
        false
    }
    fn RemoveApplicationManifest(&self, _: *const c_char) -> vr::EVRApplicationError {
        crate::warn_unimplemented!("RemoveApplicationManifest");
        vr::EVRApplicationError::None
    }
    fn AddApplicationManifest(&self, _: *const c_char, _: bool) -> vr::EVRApplicationError {
        crate::warn_unimplemented!("AddApplicationManifest");
        vr::EVRApplicationError::None
    }

    fn RegisterSubprocess(&self, _: u32) -> vr::EVRApplicationError {
        crate::warn_unimplemented!("RegisterSubprocess");
        vr::EVRApplicationError::None
    }
}

impl vr::IVRApplications006On007 for Applications {
    fn GetTransitionState(&self) -> vr::EVRApplicationTransitionState {
        crate::warn_unimplemented!("GetTransitionState");
        vr::EVRApplicationTransitionState::None
    }
    fn GetApplicationsTransitionStateNameFromEnum(
        &self,
        state: vr::EVRApplicationTransitionState,
    ) -> *const ::std::os::raw::c_char {
        crate::warn_unimplemented!("GetApplicationsTransitionStateNameFromEnum");
        match state {
            vr::EVRApplicationTransitionState::None => c"None".as_ptr(),
            vr::EVRApplicationTransitionState::OldAppQuitSent => c"OldAppQuitSent".as_ptr(),
            vr::EVRApplicationTransitionState::WaitingForExternalLaunch => {
                c"WaitingForExternalLaunch".as_ptr()
            }
            vr::EVRApplicationTransitionState::NewAppLaunched => c"NewAppLaunched".as_ptr(),
        }
    }
    fn IsQuitUserPromptRequested(&self) -> bool {
        crate::warn_unimplemented!("IsQuitUserPromptRequested");
        false
    }
}

/// Writes an empty C string, so a caller that reads the buffer back sees a
/// terminated string rather than whatever was there before.
fn write_empty(buf: *mut c_char, len: u32) {
    if !buf.is_null() && len > 0 {
        unsafe { buf.write(0) };
    }
}

fn write_error(ptr: *mut vr::EVRApplicationError, error: vr::EVRApplicationError) {
    if !ptr.is_null() {
        unsafe { ptr.write(error) };
    }
}
