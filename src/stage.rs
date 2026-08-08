//! Loading of compositor stage override models.
//!
//! Apps can install a 3D environment ("stage") shown by the compositor while
//! the app has faded to the grid, via IVRCompositor::SetStageOverride_Async.
//! Half-Life: Alyx uses this for its loading/"Press Trigger to Start" screens,
//! passing an absolute path to a Wavefront OBJ (e.g.
//! `.../hlvr/models/ui/dioramas/startup.obj`) with a single-channel BC4 DDS
//! texture next to it and render settings describing a tint and a vignette.
//!
//! This module is graphics API agnostic: it parses the model and texture into
//! plain buffers for a backend to upload.

use log::warn;
use obj::{IndexTuple, ObjData};
use openvr as vr;
use std::collections::HashMap;
use std::fmt;
use std::path::Path;

#[derive(Debug)]
pub enum StageLoadError {
    Io(std::io::Error),
    Obj(String),
    Dds(&'static str),
    Model(&'static str),
}

impl fmt::Display for StageLoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "io error: {e}"),
            Self::Obj(e) => write!(f, "obj parse error: {e}"),
            Self::Dds(e) => write!(f, "dds parse error: {e}"),
            Self::Model(e) => write!(f, "invalid model: {e}"),
        }
    }
}

impl From<std::io::Error> for StageLoadError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct StageVertex {
    pub position: [f32; 3],
    pub uv: [f32; 2],
}

/// Subset of DDS formats games actually use for stage textures. All are
/// natively supported upload formats on desktop Vulkan.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum StageTextureFormat {
    /// Single channel, 8 bytes per 4x4 block. Used with greyscale render
    /// settings (sample as RRR1).
    Bc4,
    /// RGB(A1), 8 bytes per 4x4 block.
    Bc1,
    /// RGBA, 16 bytes per 4x4 block.
    Bc3,
    /// Two channel, 16 bytes per 4x4 block.
    Bc5,
    /// RGBA, 16 bytes per 4x4 block (DX10 header).
    Bc7,
}

impl StageTextureFormat {
    pub fn bytes_per_block(&self) -> usize {
        match self {
            Self::Bc4 | Self::Bc1 => 8,
            Self::Bc3 | Self::Bc5 | Self::Bc7 => 16,
        }
    }

    /// Whether the texture has a single (red) channel that should be
    /// broadcast to RGB when sampling.
    #[allow(dead_code, reason = "used by the stage renderer (WIP)")]
    pub fn is_single_channel(&self) -> bool {
        matches!(self, Self::Bc4)
    }
}

#[derive(Debug, PartialEq)]
pub struct StageMip {
    pub width: u32,
    pub height: u32,
    /// Range into StageTexture::data.
    pub offset: usize,
    pub len: usize,
}

pub struct StageTexture {
    pub width: u32,
    pub height: u32,
    pub format: StageTextureFormat,
    pub mips: Vec<StageMip>,
    /// Block-compressed pixel data, mip levels in order.
    #[allow(dead_code, reason = "used by the stage renderer (WIP)")]
    pub data: Vec<u8>,
}

pub struct StageModel {
    pub vertices: Vec<StageVertex>,
    pub indices: Vec<u32>,
    pub texture: Option<StageTexture>,
    #[allow(dead_code, reason = "used by the stage renderer (WIP)")]
    pub transform: vr::HmdMatrix34_t,
    #[allow(dead_code, reason = "used by the stage renderer (WIP)")]
    pub settings: vr::Compositor_StageRenderSettings,
}

impl StageModel {
    pub fn load(
        path: &Path,
        transform: vr::HmdMatrix34_t,
        settings: vr::Compositor_StageRenderSettings,
    ) -> Result<Self, StageLoadError> {
        let obj_bytes = std::fs::read(path)?;
        let obj = ObjData::load_buf(obj_bytes.as_slice())
            .map_err(|e| StageLoadError::Obj(e.to_string()))?;
        let (vertices, indices) = mesh_from_obj(&obj)?;

        // The MTL typically references a texture by an extension that doesn't
        // ship (Alyx's startup.mtl says startup.png, but only startup.dds
        // exists), so just look for a sibling DDS with the model's stem.
        let texture = match parse_dds(&path.with_extension("dds")) {
            Ok(t) => Some(t),
            Err(StageLoadError::Io(e)) if e.kind() == std::io::ErrorKind::NotFound => None,
            Err(e) => {
                warn!("Failed to load stage texture: {e}");
                None
            }
        };

        Ok(Self {
            vertices,
            indices,
            texture,
            transform,
            settings,
        })
    }
}

fn mesh_from_obj(obj: &ObjData) -> Result<(Vec<StageVertex>, Vec<u32>), StageLoadError> {
    let mut vertices: Vec<StageVertex> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();
    let mut vertex_map: HashMap<IndexTuple, u32> = HashMap::new();

    let mut map_vertex_index = |idx: IndexTuple| -> Result<u32, StageLoadError> {
        if let Some(&i) = vertex_map.get(&idx) {
            return Ok(i);
        }

        let position = *obj
            .position
            .get(idx.0)
            .ok_or(StageLoadError::Model("position index out of range"))?;
        let uv = match idx.1 {
            Some(t) => {
                let t = obj
                    .texture
                    .get(t)
                    .ok_or(StageLoadError::Model("texture index out of range"))?;
                // OBJ has V up, graphics APIs sample V down.
                [t[0], 1.0 - t[1]]
            }
            None => [0.0, 0.0],
        };

        let new_index = u32::try_from(vertices.len())
            .map_err(|_| StageLoadError::Model("too many vertices"))?;
        vertices.push(StageVertex { position, uv });
        vertex_map.insert(idx, new_index);
        Ok(new_index)
    };

    for object in &obj.objects {
        for group in &object.groups {
            for poly in &group.polys {
                let poly_indices = &poly.0;

                if poly_indices.len() < 3 {
                    warn!("Discarding stage polygon with less than 3 indices.");
                    continue;
                }

                if poly_indices.len() > 4 {
                    warn!(
                        "Stage OBJ has {}-gon; using fan triangulation (may be wrong for concave faces)",
                        poly_indices.len()
                    );
                }

                let i0 = map_vertex_index(poly_indices[0])?;
                for i in 1..(poly_indices.len() - 1) {
                    let i1 = map_vertex_index(poly_indices[i])?;
                    let i2 = map_vertex_index(poly_indices[i + 1])?;
                    indices.extend([i0, i1, i2]);
                }
            }
        }
    }

    if indices.is_empty() {
        return Err(StageLoadError::Model("no triangles"));
    }

    Ok((vertices, indices))
}

// DDS header layout: https://learn.microsoft.com/en-us/windows/win32/direct3ddds/dds-header
const DDS_MAGIC: &[u8; 4] = b"DDS ";
const DDS_HEADER_SIZE: usize = 128;
const DDS_DX10_HEADER_SIZE: usize = DDS_HEADER_SIZE + 20;

fn parse_dds(path: &Path) -> Result<StageTexture, StageLoadError> {
    let bytes = std::fs::read(path)?;
    if bytes.len() < DDS_HEADER_SIZE || &bytes[0..4] != DDS_MAGIC {
        return Err(StageLoadError::Dds("bad magic"));
    }

    let dword = |offset: usize| u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());

    let height = dword(12);
    let width = dword(16);
    let mip_count = dword(28).max(1);
    let fourcc = &bytes[84..88];

    let (format, data_start) = match fourcc {
        b"BC4U" | b"ATI1" => (StageTextureFormat::Bc4, DDS_HEADER_SIZE),
        b"DXT1" => (StageTextureFormat::Bc1, DDS_HEADER_SIZE),
        b"DXT4" | b"DXT5" => (StageTextureFormat::Bc3, DDS_HEADER_SIZE),
        b"BC5U" | b"ATI2" => (StageTextureFormat::Bc5, DDS_HEADER_SIZE),
        b"DX10" => {
            if bytes.len() < DDS_DX10_HEADER_SIZE {
                return Err(StageLoadError::Dds("truncated DX10 header"));
            }
            // DXGI_FORMAT at the start of the extension header
            match dword(DDS_HEADER_SIZE) {
                80 => (StageTextureFormat::Bc4, DDS_DX10_HEADER_SIZE), // DXGI_FORMAT_BC4_UNORM
                71 => (StageTextureFormat::Bc1, DDS_DX10_HEADER_SIZE), // DXGI_FORMAT_BC1_UNORM
                77 => (StageTextureFormat::Bc3, DDS_DX10_HEADER_SIZE), // DXGI_FORMAT_BC3_UNORM
                83 => (StageTextureFormat::Bc5, DDS_DX10_HEADER_SIZE), // DXGI_FORMAT_BC5_UNORM
                98 => (StageTextureFormat::Bc7, DDS_DX10_HEADER_SIZE), // DXGI_FORMAT_BC7_UNORM
                _ => return Err(StageLoadError::Dds("unsupported DXGI format")),
            }
        }
        _ => return Err(StageLoadError::Dds("unsupported format")),
    };

    let mut mips = Vec::with_capacity(mip_count as usize);
    let mut offset = 0;
    let data = &bytes[data_start..];
    for level in 0..mip_count {
        let w = (width >> level).max(1);
        let h = (height >> level).max(1);
        let len = (w.div_ceil(4) * h.div_ceil(4)) as usize * format.bytes_per_block();
        if offset + len > data.len() {
            return Err(StageLoadError::Dds("truncated pixel data"));
        }
        mips.push(StageMip {
            width: w,
            height: h,
            offset,
            len,
        });
        offset += len;
    }

    Ok(StageTexture {
        width,
        height,
        format,
        mips,
        data: data.to_vec(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_temp(name: &str, contents: &[u8]) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("xrizer-stage-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(name);
        std::fs::write(&path, contents).unwrap();
        path
    }

    fn synthetic_dds(width: u32, height: u32, mip_count: u32, fourcc: &[u8; 4]) -> Vec<u8> {
        let mut bytes = vec![0u8; DDS_HEADER_SIZE];
        bytes[0..4].copy_from_slice(DDS_MAGIC);
        bytes[4..8].copy_from_slice(&124u32.to_le_bytes());
        bytes[12..16].copy_from_slice(&height.to_le_bytes());
        bytes[16..20].copy_from_slice(&width.to_le_bytes());
        bytes[28..32].copy_from_slice(&mip_count.to_le_bytes());
        bytes[84..88].copy_from_slice(fourcc);
        for level in 0..mip_count.max(1) {
            let w = (width >> level).max(1);
            let h = (height >> level).max(1);
            bytes.extend(std::iter::repeat_n(
                level as u8,
                (w.div_ceil(4) * h.div_ceil(4)) as usize * 8,
            ));
        }
        bytes
    }

    #[test]
    fn loads_obj_with_sibling_dds() {
        let obj = b"\
v 0.0 0.0 0.0\n\
v 1.0 0.0 0.0\n\
v 0.0 1.0 0.0\n\
v 1.0 1.0 0.0\n\
vt 0.0 0.0\n\
vt 1.0 0.0\n\
vt 0.0 1.0\n\
vt 1.0 1.0\n\
f 1/1 2/2 3/3\n\
f 2/2 4/4 3/3\n";
        let path = write_temp("quad.obj", obj);
        write_temp("quad.dds", &synthetic_dds(8, 4, 2, b"BC4U"));

        let model = StageModel::load(
            &path,
            vr::HmdMatrix34_t::default(),
            vr::Compositor_StageRenderSettings::default(),
        )
        .unwrap();

        assert_eq!(model.vertices.len(), 4);
        assert_eq!(model.indices, [0, 1, 2, 1, 3, 2]);
        // OBJ V is flipped
        assert_eq!(model.vertices[0].uv, [0.0, 1.0]);
        assert_eq!(model.vertices[3].uv, [1.0, 0.0]);

        let tex = model.texture.expect("expected sibling dds to be found");
        assert_eq!(tex.format, StageTextureFormat::Bc4);
        assert_eq!((tex.width, tex.height), (8, 4));
        assert_eq!(
            tex.mips,
            [
                StageMip {
                    width: 8,
                    height: 4,
                    offset: 0,
                    len: 16
                },
                StageMip {
                    width: 4,
                    height: 2,
                    offset: 16,
                    len: 8
                }
            ]
        );
        assert_eq!(tex.data.len(), 24);
        assert!(tex.data[..16].iter().all(|&b| b == 0));
        assert!(tex.data[16..].iter().all(|&b| b == 1));
    }

    #[test]
    fn loads_obj_without_texture() {
        let obj = b"\
v 0.0 0.0 0.0\n\
v 1.0 0.0 0.0\n\
v 0.0 1.0 0.0\n\
f 1 2 3\n";
        let path = write_temp("untextured.obj", obj);

        let model = StageModel::load(
            &path,
            vr::HmdMatrix34_t::default(),
            vr::Compositor_StageRenderSettings::default(),
        )
        .unwrap();

        assert_eq!(model.vertices.len(), 3);
        assert!(model.texture.is_none());
        assert_eq!(model.vertices[0].uv, [0.0, 0.0]);
    }

    /// Validates the loader against a real stage model, e.g.:
    /// XRIZER_TEST_STAGE_OBJ=".../hlvr/models/ui/dioramas/startup.obj" cargo test load_real_stage
    #[test]
    fn load_real_stage_model_if_provided() {
        let Ok(path) = std::env::var("XRIZER_TEST_STAGE_OBJ") else {
            return;
        };
        let model = StageModel::load(
            Path::new(&path),
            vr::HmdMatrix34_t::default(),
            vr::Compositor_StageRenderSettings::default(),
        )
        .unwrap();
        assert!(!model.vertices.is_empty());
        assert_eq!(model.indices.len() % 3, 0);
        let max_index = *model.indices.iter().max().unwrap() as usize;
        assert!(max_index < model.vertices.len());
        println!(
            "loaded {path}: {} vertices, {} triangles, texture: {:?}",
            model.vertices.len(),
            model.indices.len() / 3,
            model.texture.as_ref().map(|t| (
                t.width,
                t.height,
                t.format,
                t.mips.len(),
                t.data.len()
            )),
        );
    }

    #[test]
    fn rejects_bad_dds() {
        let path = write_temp("bad.dds", b"not a dds file at all........");
        assert!(matches!(
            parse_dds(&path),
            Err(StageLoadError::Dds("bad magic"))
        ));

        let truncated = {
            let mut b = synthetic_dds(16, 16, 4, b"BC4U");
            b.truncate(DDS_HEADER_SIZE + 8);
            b
        };
        let path = write_temp("truncated.dds", &truncated);
        assert!(matches!(
            parse_dds(&path),
            Err(StageLoadError::Dds("truncated pixel data"))
        ));
    }
}
