use std::any::TypeId;
use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::sync::Mutex;

use glam::{Mat4, Quat, Vec3};
use openvr as vr;
use openxr as xr;
use openxr::sys::Handle;

use crate::input::BoundPoseType;
use crate::input::profiles::knuckles::Knuckles;
#[cfg(feature = "monado")]
use crate::input::profiles::vive_tracker::ViveTracker;
#[cfg(feature = "monado")]
use openxr_mndx_xdev_space::{SessionXDevExtensionMNDX, XDev, XR_MNDX_XDEV_SPACE_EXTENSION_NAME};

use crate::input::profiles::{PoseTransformations, ProfileProperties};
use crate::openxr_data::{self, Hand, OpenXrData, SessionData};
use crate::tracy_span;
use log::trace;

use super::{Input, InteractionProfile, profiles::MainAxisType};

pub enum TrackedDeviceType {
    Hmd,
    Controller {
        hand: Hand,
        hand_tracker: Option<xr::HandTracker>,
        skeleton_cache: Mutex<HashMap<u64, Option<xr::HandJointLocations>>>,
    },
    #[cfg(feature = "monado")]
    GenericTracker {
        space: xr::Space,
        serial: CString,
    },
}

impl std::fmt::Debug for TrackedDeviceType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TrackedDeviceType::Hmd => write!(f, "HMD"),
            TrackedDeviceType::Controller { hand, .. } => write!(f, "Controller ({:?})", hand),
            #[cfg(feature = "monado")]
            TrackedDeviceType::GenericTracker { serial, .. } => {
                write!(f, "Generic Tracker ({})", serial.to_string_lossy())
            }
        }
    }
}

pub struct ProfileData {
    properties: &'static ProfileProperties,
    get_hand_offset: fn(Hand) -> Mat4,
    get_render_model_component: fn(super::profiles::paths::DynSubpath) -> Option<&'static CStr>,
    get_pose_transformation: fn(BoundPoseType) -> Option<PoseTransformations>,
    /// For Knuckles, the skeleton thumb tries to accurately match where the physical
    /// thumb is, e.g. the curl depends on which part of the touchpad is being touched,
    /// or how the thumbstick is being pushed, but in GetSkeletalSummaryData with
    /// EVRSummaryType::FromDevice the curl is set to 1 if any of touchpad, A/B,
    /// or thumbstick is being touched, so just use the skeletal input actions to
    /// determine the curl value for the thumb.
    pub force_estimated_thumb: bool,
}

impl ProfileData {
    pub fn new<P: InteractionProfile>() -> Self {
        Self {
            properties: P::properties(),
            get_hand_offset: P::offset_grip_pose,
            get_render_model_component: P::render_model_component,
            get_pose_transformation: P::pose_transformation,
            force_estimated_thumb: TypeId::of::<P>() == TypeId::of::<Knuckles>(),
        }
    }

    #[inline]
    pub fn hand_offset(&self, hand: Hand) -> Mat4 {
        (self.get_hand_offset)(hand)
    }

    #[inline]
    pub fn render_model_component(
        &self,
        subpath: super::profiles::paths::DynSubpath,
    ) -> Option<&'static CStr> {
        (self.get_render_model_component)(subpath)
    }

    #[inline]
    pub fn pose_transformation(&self, hand: Hand, pose_type: BoundPoseType) -> Option<Mat4> {
        (self.get_pose_transformation)(pose_type).map(|transforms| match hand {
            Hand::Left => transforms.left_hand,
            Hand::Right => transforms.right_hand,
        })
    }
}

pub struct TrackedDevice {
    device_type: TrackedDeviceType,
    pub profile_data: Option<ProfileData>,
    pub profile_path: xr::Path,
    pub connected: bool,
    pub previous_connected: bool,
    /// Per-frame cache of device's _Raw_ pose.
    pose_cache: Mutex<Option<vr::TrackedDevicePose_t>>,
}

fn get_hmd_pose(
    xr_data: &OpenXrData<impl crate::openxr_data::Compositor>,
    session_data: &SessionData,
    origin: vr::ETrackingUniverseOrigin,
) -> Option<vr::TrackedDevicePose_t> {
    let (location, velocity) = {
        session_data
            .view_space
            .relate(
                session_data.get_space_for_origin(origin),
                xr_data.display_time.get(),
            )
            .ok()?
    };

    Some(vr::space_relation_to_openvr_pose(location, velocity))
}

/// Linear velocity gained by a point at `transform`'s translation offset from
/// the raw pose, due to the controller's angular velocity: w x r, with the
/// offset arm rotated into tracking space.
fn offset_velocity_delta(transform: &Mat4, raw_orientation: Quat, angular_velocity: Vec3) -> Vec3 {
    let arm = raw_orientation * transform.w_axis.truncate();
    angular_velocity.cross(arm)
}

fn get_controller_pose(
    xr_data: &OpenXrData<impl crate::openxr_data::Compositor>,
    session_data: &SessionData,
    controller: &TrackedDevice,
    origin: vr::ETrackingUniverseOrigin,
    pose_type: Option<BoundPoseType>,
) -> Option<vr::TrackedDevicePose_t> {
    let pose_data = session_data.input_data.pose_data.get()?;

    let spaces = match controller.get_controller_hand().unwrap() {
        Hand::Left => &pose_data.left_space,
        Hand::Right => &pose_data.right_space,
    };

    let (mut location, mut velocity) = if let Some(raw) =
        spaces.try_get_or_init_raw(&controller.profile_data, session_data, pose_data)
    {
        raw.relate(
            session_data.get_space_for_origin(origin),
            xr_data.display_time.get(),
        )
        .ok()?
    } else {
        trace!("Failed to get raw space, returning empty pose");
        (xr::SpaceLocation::default(), xr::SpaceVelocity::default())
    };

    if crate::quirks::synthesized_velocity()
        && location.location_flags.contains(
            xr::SpaceLocationFlags::POSITION_VALID | xr::SpaceLocationFlags::ORIENTATION_VALID,
        )
    {
        let pos = location.pose.position;
        let rot = location.pose.orientation;
        if let Some(v) = spaces.update_history_and_velocity(
            xr_data.display_time.get().as_nanos(),
            Vec3::new(pos.x, pos.y, pos.z),
            Quat::from_xyzw(rot.x, rot.y, rot.z, rot.w),
            origin,
        ) {
            let linear = v
                .linear
                .clamp_length_max(crate::quirks::MAX_SYNTHESIZED_SPEED);
            velocity.linear_velocity = xr::Vector3f {
                x: linear.x,
                y: linear.y,
                z: linear.z,
            };
            let angular = v
                .angular
                .clamp_length_max(crate::quirks::MAX_SYNTHESIZED_ANGULAR_SPEED);
            velocity.angular_velocity = xr::Vector3f {
                x: angular.x,
                y: angular.y,
                z: angular.z,
            };
            velocity.velocity_flags |=
                xr::SpaceVelocityFlags::LINEAR_VALID | xr::SpaceVelocityFlags::ANGULAR_VALID;
        }
    }

    // Transform location & orientation based on profile's hand+pose
    // transformation matrix.
    if let Some(p_type) = pose_type {
        // An offset point on a rotating controller moves faster than the raw
        // pose - without the w x r term, throws computed from this pose's
        // velocity come out weak or dead (most visible in wrist-flick throws).
        if let Some(transform) = controller.pose_offset(p_type)
            && velocity.velocity_flags.contains(
                xr::SpaceVelocityFlags::LINEAR_VALID | xr::SpaceVelocityFlags::ANGULAR_VALID,
            )
        {
            let o = location.pose.orientation;
            let raw_orientation = Quat::from_xyzw(o.x, o.y, o.z, o.w);
            let angular = Vec3::new(
                velocity.angular_velocity.x,
                velocity.angular_velocity.y,
                velocity.angular_velocity.z,
            );
            let delta = offset_velocity_delta(&transform, raw_orientation, angular);
            velocity.linear_velocity.x += delta.x;
            velocity.linear_velocity.y += delta.y;
            velocity.linear_velocity.z += delta.z;
        }
        location.pose = controller.transform_pose(location.pose, p_type);
    }

    Some(vr::space_relation_to_openvr_pose(location, velocity))
}

#[cfg(feature = "monado")]
fn get_generic_tracker_pose(
    xr_data: &OpenXrData<impl crate::openxr_data::Compositor>,
    session_data: &SessionData,
    tracker: &TrackedDevice,
    origin: vr::ETrackingUniverseOrigin,
) -> Option<vr::TrackedDevicePose_t> {
    let TrackedDeviceType::GenericTracker { space, .. } = tracker.get_type() else {
        return None;
    };

    let (location, velocity) = space
        .relate(
            session_data.get_space_for_origin(origin),
            xr_data.display_time.get(),
        )
        .ok()?;

    Some(vr::space_relation_to_openvr_pose(location, velocity))
}

impl TrackedDevice {
    pub(super) fn new(
        device_type: TrackedDeviceType,
        profile_path: Option<xr::Path>,
        profile_data: Option<ProfileData>,
    ) -> Self {
        Self {
            profile_data,
            profile_path: profile_path.unwrap_or(xr::Path::NULL),
            connected: matches!(device_type, TrackedDeviceType::Hmd),
            device_type,
            previous_connected: false,
            pose_cache: Mutex::new(None),
        }
    }

    pub fn get_pose(
        &self,
        xr_data: &OpenXrData<impl crate::openxr_data::Compositor>,
        session_data: &SessionData,
        origin: vr::ETrackingUniverseOrigin,
        pose_type: Option<BoundPoseType>,
    ) -> Option<vr::TrackedDevicePose_t> {
        // Grab or generate the cached Raw pose
        let mut pose_cache = self.pose_cache.lock().unwrap();
        let cache_val = if let Some(pose) = *pose_cache {
            Some(pose)
        } else {
            *pose_cache = match self.device_type {
                TrackedDeviceType::Hmd => get_hmd_pose(xr_data, session_data, origin),
                TrackedDeviceType::Controller { .. } => {
                    get_controller_pose(xr_data, session_data, self, origin, None)
                }
                #[cfg(feature = "monado")]
                TrackedDeviceType::GenericTracker { .. } => {
                    get_generic_tracker_pose(xr_data, session_data, self, origin)
                }
            }
            .map(|mut pose| {
                // A controller the cameras have lost sight of stops reporting a
                // position, but it is still plugged in - SteamVR keeps reporting
                // it as connected and merely out of range. Saying it vanished
                // instead tells games there are no motion controllers at all,
                // which some of them decide once and never revisit.
                pose.bDeviceIsConnected = self.connected;
                pose
            });

            *pose_cache
        };

        // Return the raw pose or the transformed pose based on given `pose_type`
        cache_val
            .filter(|val| val.bPoseIsValid)
            .zip(pose_type)
            .map(|(mut val, p_type)| {
                let raw_pose = xr::Posef::from(val.mDeviceToAbsoluteTracking);
                // See offset_velocity_delta: the offset point gains w x r.
                if let Some(transform) = self.pose_offset(p_type) {
                    let o = raw_pose.orientation;
                    let delta = offset_velocity_delta(
                        &transform,
                        Quat::from_xyzw(o.x, o.y, o.z, o.w),
                        Vec3::from_array(val.vAngularVelocity.v),
                    );
                    val.vVelocity.v[0] += delta.x;
                    val.vVelocity.v[1] += delta.y;
                    val.vVelocity.v[2] += delta.z;
                }
                val.mDeviceToAbsoluteTracking =
                    vr::HmdMatrix34_t::from(self.transform_pose(raw_pose, p_type));
                val
            })
            .or(cache_val)
    }

    pub fn get_hand_skeleton(
        &self,
        xr_data: &OpenXrData<impl crate::openxr_data::Compositor>,
        base: &xr::Space,
    ) -> Option<xr::HandJointLocations> {
        let TrackedDeviceType::Controller {
            hand_tracker,
            skeleton_cache,
            ..
        } = self.get_type()
        else {
            return None;
        };
        let mut skeleton_cache = skeleton_cache.lock().unwrap();
        if let Some(skeleton) = skeleton_cache.get(&base.as_raw().into_raw()) {
            return *skeleton;
        }

        let joints = base
            .locate_hand_joints(hand_tracker.as_ref()?, xr_data.display_time.get())
            .unwrap_or_default();
        skeleton_cache.insert(base.as_raw().into_raw(), joints);
        joints
    }

    pub fn clear_pose_cache(&self) {
        std::mem::take(&mut *self.pose_cache.lock().unwrap());
        if let TrackedDeviceType::Controller { skeleton_cache, .. } = self.get_type() {
            skeleton_cache.lock().unwrap().clear();
        }
    }

    pub fn has_connected_changed(&mut self) -> bool {
        if self.previous_connected != self.connected {
            self.previous_connected = self.connected;
            true
        } else {
            false
        }
    }

    pub fn get_type(&self) -> &TrackedDeviceType {
        &self.device_type
    }

    pub fn get_controller_hand(&self) -> Option<Hand> {
        match self.device_type {
            TrackedDeviceType::Controller { hand, .. } => Some(hand),
            _ => None,
        }
    }

    /// The transformation matrix for the given pose type, if the device's
    /// profile defines one.
    pub fn pose_offset(&self, pose_type: BoundPoseType) -> Option<Mat4> {
        let profile = self.profile_data.as_ref()?;
        let hand = self.get_controller_hand()?;
        profile.pose_transformation(hand, pose_type)
    }

    /// Modify a pose's position & orientation if the device defines a
    /// transformation for the given pose type.
    pub fn transform_pose(&self, raw_pose: xr::Posef, pose_type: BoundPoseType) -> xr::Posef {
        self.profile_data
            .as_ref()
            .and_then(|profile_data| {
                self.get_controller_hand().and_then(|hand| {
                    profile_data
                        .pose_transformation(hand, pose_type)
                        .map(|location_transform| {
                            let pose_mat = Mat4::from_rotation_translation(
                                Quat::from_xyzw(
                                    raw_pose.orientation.x,
                                    raw_pose.orientation.y,
                                    raw_pose.orientation.z,
                                    raw_pose.orientation.w,
                                ),
                                Vec3 {
                                    x: raw_pose.position.x,
                                    y: raw_pose.position.y,
                                    z: raw_pose.position.z,
                                },
                            );
                            let (_, new_quat, new_vec) =
                                (pose_mat * location_transform).to_scale_rotation_translation();
                            let [quat_x, quat_y, quat_z, quat_w] = new_quat.to_array();
                            xr::Posef {
                                orientation: xr::Quaternionf {
                                    x: quat_x,
                                    y: quat_y,
                                    z: quat_z,
                                    w: quat_w,
                                },
                                position: xr::Vector3f {
                                    x: new_vec.x,
                                    y: new_vec.y,
                                    z: new_vec.z,
                                },
                            }
                        })
                })
            })
            .unwrap_or(raw_pose)
    }

    fn get_string_property(&self, property: vr::ETrackedDeviceProperty) -> Option<&CStr> {
        let hand = match self.device_type {
            TrackedDeviceType::Controller { hand, .. } => hand,
            _ => Hand::Left,
        };

        let data = self.profile_data.as_ref()?.properties;

        match property {
            // Audica likes to apply controller specific tweaks via this property
            vr::ETrackedDeviceProperty::ControllerType_String => Some(data.openvr_controller_type),
            // I Expect You To Die 3 identifies controllers with this property -
            // why it couldn't just use ControllerType instead is beyond me...
            // Because some controllers have different model names for each hand......
            vr::ETrackedDeviceProperty::ModelNumber_String => Some(*data.model.get(hand)),
            // Resonite won't recognize controllers without this
            vr::ETrackedDeviceProperty::RenderModelName_String => {
                Some(*data.render_model_name.get(hand))
            }
            vr::ETrackedDeviceProperty::RegisteredDeviceType_String => {
                Some(*data.registered_device_type.get(hand))
            }
            vr::ETrackedDeviceProperty::TrackingSystemName_String => {
                Some(data.tracking_system_name)
            }
            // Required for controllers to be acknowledged in I Expect You To Die 3
            vr::ETrackedDeviceProperty::SerialNumber_String => match self.get_type() {
                TrackedDeviceType::Controller { .. } => Some(*data.serial_number.get(hand)),
                #[cfg(feature = "monado")]
                TrackedDeviceType::GenericTracker { serial, .. } => Some(serial.as_c_str()),
                TrackedDeviceType::Hmd => unreachable!(),
            },
            vr::ETrackedDeviceProperty::ManufacturerName_String => Some(data.manufacturer_name),
            _ => None,
        }
    }

    fn get_int_property(&self, property: vr::ETrackedDeviceProperty) -> Option<i32> {
        match self.device_type {
            TrackedDeviceType::Controller { .. } => {
                let data = self.profile_data.as_ref()?.properties;

                match property {
                    vr::ETrackedDeviceProperty::Axis0Type_Int32 => match data.main_axis {
                        MainAxisType::Thumbstick => Some(vr::EVRControllerAxisType::Joystick as _),
                        MainAxisType::Trackpad => Some(vr::EVRControllerAxisType::TrackPad as _),
                    },
                    vr::ETrackedDeviceProperty::Axis1Type_Int32 => {
                        Some(vr::EVRControllerAxisType::Trigger as _)
                    }
                    vr::ETrackedDeviceProperty::Axis2Type_Int32 => {
                        // This is actually the grip, and gets recognized as such
                        Some(vr::EVRControllerAxisType::Trigger as _)
                    }
                    // TODO: report knuckles trackpad?
                    vr::ETrackedDeviceProperty::Axis3Type_Int32
                    | vr::ETrackedDeviceProperty::Axis4Type_Int32 => {
                        Some(vr::EVRControllerAxisType::None as _)
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn get_uint_property(&self, property: vr::ETrackedDeviceProperty) -> Option<u64> {
        match self.device_type {
            TrackedDeviceType::Controller { .. } => {
                let data = self.profile_data.as_ref()?.properties;

                match property {
                    vr::ETrackedDeviceProperty::SupportedButtons_Uint64 => {
                        Some(data.legacy_buttons_mask)
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }
}

pub struct SubactionPaths {
    pub left: xr::Path,
    pub right: xr::Path,
}

impl SubactionPaths {
    pub fn new(instance: &xr::Instance) -> Self {
        let left = instance
            .string_to_path("/user/hand/left")
            .expect("Failed to convert string to path");
        let right = instance
            .string_to_path("/user/hand/right")
            .expect("Failed to convert string to path");

        Self { left, right }
    }
}

pub struct TrackedDeviceList {
    devices: Vec<TrackedDevice>,
}

impl Default for TrackedDeviceList {
    fn default() -> Self {
        Self {
            devices: vec![TrackedDevice::new(TrackedDeviceType::Hmd, None, None)],
        }
    }
}

impl TrackedDeviceList {
    pub(super) fn get_device(
        &self,
        device_index: vr::TrackedDeviceIndex_t,
    ) -> Option<&TrackedDevice> {
        self.devices.get(device_index as usize)
    }
    pub(super) fn get_device_mut(
        &mut self,
        device_index: vr::TrackedDeviceIndex_t,
    ) -> Option<&mut TrackedDevice> {
        self.devices.get_mut(device_index as usize)
    }

    pub(super) fn push_device(
        &mut self,
        device: TrackedDevice,
    ) -> Result<vr::TrackedDeviceIndex_t, vr::EVRInputError> {
        let index = self.devices.len() as vr::TrackedDeviceIndex_t;

        if index >= vr::k_unMaxTrackedDeviceCount {
            return Err(vr::EVRInputError::MaxCapacityReached);
        }

        self.devices.push(device);

        Ok(index)
    }

    pub(super) fn get_controller(&self, hand: Hand) -> Option<&TrackedDevice> {
        self.get_device(self.get_controller_index(hand)?)
    }
    pub(super) fn get_controller_mut(&mut self, hand: Hand) -> Option<&mut TrackedDevice> {
        self.get_device_mut(self.get_controller_index(hand)?)
    }

    fn get_controller_index(&self, hand: Hand) -> Option<vr::TrackedDeviceIndex_t> {
        self.iter()
            .enumerate()
            .find(|(_, device)| device.get_controller_hand() == Some(hand))
            .map(|(i, _)| i as vr::TrackedDeviceIndex_t)
    }

    #[cfg(feature = "monado")]
    pub(super) fn create_monado_generic_trackers(
        &mut self,
        xr_data: &OpenXrData<impl crate::openxr_data::Compositor>,
        session_data: &SessionData,
    ) -> xr::Result<()> {
        if !xr_data
            .enabled_extensions
            .other
            .contains(&[XR_MNDX_XDEV_SPACE_EXTENSION_NAME.as_bytes(), b"\0"].concat())
        {
            return Ok(());
        }

        self.devices.retain(|device| {
            !matches!(device.device_type, TrackedDeviceType::GenericTracker { .. })
        });

        // Trackers identify as Vive Trackers, which some games sniff to pick a
        // controller scheme (e.g. SUPERHOT VR switches to its Vive scheme when
        // it sees one), so allow capping or disabling them per game.
        let default_max = if crate::quirks::get().no_generic_trackers {
            0
        } else {
            usize::MAX
        };
        let max_generic_trackers = std::env::var("XRIZER_MAX_TRACKERS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(default_max)
            .min(vr::k_unMaxTrackedDeviceCount as usize - self.devices.len());
        let extra_tracker_serials = std::env::var("XRIZER_TRACKER_SERIALS")
            .map_or(vec![], |trackers| {
                trackers.split(";").map(|t| t.to_string()).collect()
            });

        let mut xdevs: Vec<XDev> = session_data
            .session
            .get_xdev_list()?
            .enumerate_xdevs()?
            .into_iter()
            .filter(|xdev| {
                xdev.can_create_space()
                    && (xdev.name().to_lowercase().contains("tracker")
                        || extra_tracker_serials.contains(&xdev.serial().to_string()))
            })
            .collect();

        xdevs.truncate(max_generic_trackers);

        log::info!(
            "Creating {} generic trackers via Monado XDev extension",
            xdevs.len()
        );

        let trackers = xdevs.into_iter().map(|xdev| {
            let serial = CString::new(xdev.serial()).unwrap();
            let space = xdev.create_space(xr::Posef::IDENTITY).unwrap();
            let mut tracker = TrackedDevice::new(
                TrackedDeviceType::GenericTracker { serial, space },
                None,
                Some(ProfileData::new::<ViveTracker>()),
            );
            tracker.connected = true;
            tracker
        });
        self.devices.extend(trackers);

        Ok(())
    }

    pub fn iter(&self) -> impl Iterator<Item = &TrackedDevice> {
        self.devices.iter()
    }
    pub fn iter_mut(&mut self) -> impl Iterator<Item = &mut TrackedDevice> {
        self.devices.iter_mut()
    }
}

impl<C: openxr_data::Compositor> Input<C> {
    pub fn get_poses(
        &self,
        poses: &mut [vr::TrackedDevicePose_t],
        origin: Option<vr::ETrackingUniverseOrigin>,
    ) {
        tracy_span!();
        let session_data = self.openxr.session_data.get();
        let devices = session_data.input_data.devices.read().unwrap();

        for (i, pose) in poses.iter_mut().enumerate() {
            let device = devices.get_device(i as u32);

            if let Some(device) = device {
                *pose = device
                    .get_pose(
                        &self.openxr,
                        &session_data,
                        origin.unwrap_or(session_data.current_origin),
                        None,
                    )
                    .unwrap_or_default();
            }
        }

        // Games without an action manifest read their controller poses from
        // here, so this is where to look when hands or a laser pointer don't
        // follow the controllers. Once a second is enough to see whether the
        // positions move with the hands or sit still.
        static POSE_LOG_TICK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if POSE_LOG_TICK
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            .is_multiple_of(90)
        {
            let describe = |index: Option<vr::TrackedDeviceIndex_t>| match index
                .and_then(|i| poses.get(i as usize))
            {
                Some(p) => {
                    let m = &p.mDeviceToAbsoluteTracking.m;
                    format!(
                        "({:.3}, {:.3}, {:.3}) valid={} connected={} tracking={:?}",
                        m[0][3],
                        m[1][3],
                        m[2][3],
                        p.bPoseIsValid,
                        p.bDeviceIsConnected,
                        p.eTrackingResult
                    )
                }
                None => "not requested".to_string(),
            };

            log::info!(
                "legacy poses ({} requested, origin {:?}): hmd {} | left {} | right {}",
                poses.len(),
                origin.unwrap_or(session_data.current_origin),
                describe(Some(vr::k_unTrackedDeviceIndex_Hmd)),
                describe(devices.get_controller_index(Hand::Left)),
                describe(devices.get_controller_index(Hand::Right)),
            );
        }
    }

    pub fn get_controller_pose(
        &self,
        hand: Hand,
        origin: Option<vr::ETrackingUniverseOrigin>,
        pose_type: Option<BoundPoseType>,
    ) -> Option<vr::TrackedDevicePose_t> {
        let session_data = self.openxr.session_data.get();
        let controller_index = session_data
            .input_data
            .devices
            .read()
            .unwrap()
            .get_controller_index(hand)?;

        self.get_device_pose(controller_index, origin, pose_type)
    }

    pub fn get_device_pose(
        &self,
        index: vr::TrackedDeviceIndex_t,
        origin: Option<vr::ETrackingUniverseOrigin>,
        pose_type: Option<BoundPoseType>,
    ) -> Option<vr::TrackedDevicePose_t> {
        tracy_span!();

        let session_data = self.openxr.session_data.get();
        let devices = session_data.input_data.devices.read().unwrap();

        devices.get_device(index)?.get_pose(
            &self.openxr,
            &session_data,
            origin.unwrap_or(session_data.current_origin),
            pose_type,
        )
    }

    pub fn is_device_connected(&self, index: vr::TrackedDeviceIndex_t) -> bool {
        let session_data = self.openxr.session_data.get();
        let devices = session_data.input_data.devices.read().unwrap();

        devices.get_device(index).is_some_and(|d| d.connected)
    }

    pub fn device_index_to_tracked_device_class(
        &self,
        index: vr::TrackedDeviceIndex_t,
    ) -> Option<vr::ETrackedDeviceClass> {
        let session_data = self.openxr.session_data.get();
        let devices = session_data.input_data.devices.read().unwrap();
        let device = devices.get_device(index)?;

        match device.get_type() {
            TrackedDeviceType::Hmd => Some(vr::ETrackedDeviceClass::HMD),
            TrackedDeviceType::Controller { .. } => Some(vr::ETrackedDeviceClass::Controller),
            #[cfg(feature = "monado")]
            TrackedDeviceType::GenericTracker { .. } => {
                Some(vr::ETrackedDeviceClass::GenericTracker)
            }
        }
    }

    pub fn device_index_to_hand(&self, index: vr::TrackedDeviceIndex_t) -> Option<Hand> {
        let session_data = self.openxr.session_data.get();
        let devices = session_data.input_data.devices.read().unwrap();
        let device = devices.get_device(index)?;

        device.get_controller_hand()
    }

    pub fn get_controller_device_index(&self, hand: Hand) -> Option<vr::TrackedDeviceIndex_t> {
        let session_data = self.openxr.session_data.get();
        let devices = session_data.input_data.devices.read().unwrap();

        devices.get_controller_index(hand)
    }

    pub fn get_device_string_tracked_property(
        &self,
        index: vr::TrackedDeviceIndex_t,
        property: vr::ETrackedDeviceProperty,
    ) -> Option<CString> {
        let session_data = self.openxr.session_data.get();
        let devices = session_data.input_data.devices.read().unwrap();
        let device = devices.get_device(index)?;

        device.get_string_property(property).map(|s| s.to_owned())
    }

    pub fn get_device_int_tracked_property(
        &self,
        index: vr::TrackedDeviceIndex_t,
        property: vr::ETrackedDeviceProperty,
    ) -> Option<i32> {
        let session_data = self.openxr.session_data.get();
        let devices = session_data.input_data.devices.read().unwrap();
        let device = devices.get_device(index)?;

        device.get_int_property(property)
    }

    pub fn get_device_uint_tracked_property(
        &self,
        index: vr::TrackedDeviceIndex_t,
        property: vr::ETrackedDeviceProperty,
    ) -> Option<u64> {
        let session_data = self.openxr.session_data.get();
        let devices = session_data.input_data.devices.read().unwrap();
        let device = devices.get_device(index)?;

        device.get_uint_property(property)
    }
}

#[cfg(test)]
mod tests {
    use crate::input::{profiles::knuckles::Knuckles, tests::Fixture};
    use openvr as vr;

    #[test]
    #[cfg_attr(not(feature = "monado"), ignore)]
    fn get_tracker_pose() {
        let mut f = Fixture::new();
        f.load_actions(c"actions.json");
        f.set_interaction_profile::<Knuckles>(fakexr::UserPath::LeftHand);
        fakexr::add_trackers(f.input.openxr.session_data.get().session.as_raw());

        let frame = || {
            f.input.openxr.poll_events();
            f.input.frame_start_update();
        };

        // we need to wait two frames for the tracker to be connected.
        frame();
        assert!(f.input.device_index_to_tracked_device_class(2).is_none());
        frame();
        assert!(
            f.input.device_index_to_tracked_device_class(2)
                == Some(vr::ETrackedDeviceClass::GenericTracker)
        );

        let pose2 = f
            .input
            .get_device_pose(2, Some(vr::ETrackingUniverseOrigin::Seated), None);
        assert!(pose2.is_some());
    }

    #[test]
    #[cfg_attr(not(feature = "monado"), ignore)]
    fn get_tracker_serial() {
        let mut f = Fixture::new();
        f.load_actions(c"actions.json");
        f.set_interaction_profile::<Knuckles>(fakexr::UserPath::LeftHand);
        fakexr::add_trackers(f.input.openxr.session_data.get().session.as_raw());

        let frame = || {
            f.input.openxr.poll_events();
            f.input.frame_start_update();
        };

        // we need to wait two frames for the tracker to be connected.
        frame();
        assert!(f.input.device_index_to_tracked_device_class(2).is_none());
        frame();
        assert!(
            f.input.device_index_to_tracked_device_class(2)
                == Some(vr::ETrackedDeviceClass::GenericTracker)
        );

        let serial = f
            .input
            .get_device_string_tracked_property(2, vr::ETrackedDeviceProperty::SerialNumber_String)
            .unwrap();
        assert_eq!(serial.to_str().unwrap(), "FAKEXR-SERIAL");
    }
}

#[cfg(test)]
mod velocity_tests {
    use super::offset_velocity_delta;
    use glam::{Mat4, Quat, Vec3};

    #[test]
    fn offset_point_gains_omega_cross_r() {
        // 10cm offset along +X, spinning 2 rad/s around +Z, identity orientation:
        // v = w x r = (0,0,2) x (0.1,0,0) = (0, 0.2, 0)
        let transform = Mat4::from_translation(Vec3::new(0.1, 0.0, 0.0));
        let delta = offset_velocity_delta(&transform, Quat::IDENTITY, Vec3::new(0.0, 0.0, 2.0));
        assert!(
            (delta - Vec3::new(0.0, 0.2, 0.0)).length() < 1e-6,
            "{delta:?}"
        );

        // Same, but the controller is rotated 90 degrees around +Z: the arm now
        // points along +Y, so v = (0,0,2) x (0,0.1,0) = (-0.2, 0, 0)
        let rotated = Quat::from_rotation_z(std::f32::consts::FRAC_PI_2);
        let delta = offset_velocity_delta(&transform, rotated, Vec3::new(0.0, 0.0, 2.0));
        assert!(
            (delta - Vec3::new(-0.2, 0.0, 0.0)).length() < 1e-5,
            "{delta:?}"
        );

        // No rotation, no extra velocity
        let delta = offset_velocity_delta(&transform, Quat::IDENTITY, Vec3::ZERO);
        assert!(delta.length() < 1e-9);
    }
}
