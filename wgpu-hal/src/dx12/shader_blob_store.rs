//! Persistent storage for compiled shader bytecode (Neomacs fork).
//!
//! The DX12 backend compiles each shader stage's generated HLSL with FXC or
//! DXC the first time a device needs it, and keeps the result only in the
//! device's in-memory cache. Every process therefore pays for every compile
//! again; with FXC that is tens of milliseconds per stage.
//!
//! An embedder that gives a [`super::Device`] a [`ShaderBlobStore`] lets later
//! processes skip those compiles. Each compile the backend would run is
//! described by a [`ShaderBlobRequest`]. The backend asks the store for that
//! request's bytecode before compiling, and gives the store the result after
//! compiling. Storage, keys, eviction and integrity are the store's choice.

use alloc::vec::Vec;

/// A DXC version, as `IDxcVersionInfo` reports it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DxcVersion {
    pub major: u32,
    pub minor: u32,
}

/// The DXC options the backend derives from the device.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DxcOptions {
    /// Debug information on and optimizations off (`InstanceFlags::DEBUG`).
    pub debug_info: bool,
    /// `-enable-16bit-types`, for `SHADER_F16` or `SHADER_I16`.
    pub sixteen_bit_types: bool,
}

/// The compiler a request runs, with every option that changes its output.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ShaderCompiler {
    /// FXC (`d3dcompiler_47.dll`) with these `D3DCOMPILE_*` flags.
    ///
    /// FXC reports no version. Its output for a given input is valid DXBC on
    /// any Windows build, but a Windows update can change it. An embedder that
    /// wants such an update to replace its blobs adds the Windows build to its
    /// own key.
    Fxc { flags: u32 },
    /// DXC at this version, with these options.
    Dxc {
        version: DxcVersion,
        options: DxcOptions,
    },
}

/// One compile the backend would run. Two requests with the same
/// [`identity`](Self::identity) compile to the same bytecode.
#[derive(Clone, Copy, Debug)]
pub struct ShaderBlobRequest<'a> {
    pub compiler: ShaderCompiler,
    /// The target profile, such as `ps_5_1` or `vs_6_0`.
    pub target_profile: &'a str,
    pub entry_point: &'a str,
    /// The HLSL the backend generated for this stage.
    pub source: &'a str,
}

impl ShaderBlobRequest<'_> {
    /// The version of the backend's compile recipe. It changes whenever the
    /// backend changes how it compiles in a way the fields do not capture,
    /// such as an argument it always passes, so older blobs stop matching.
    pub const RECIPE: u32 = 1;

    const DOMAIN: &'static [u8] = b"wgpu-hal/dx12/shader-blob\0";

    /// An unambiguous encoding of the request: equal encodings mean equal
    /// requests. A store keys its blobs on it, for example by hashing it.
    pub fn identity(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(64 + self.source.len());
        out.extend_from_slice(Self::DOMAIN);
        out.extend_from_slice(&Self::RECIPE.to_le_bytes());
        match self.compiler {
            ShaderCompiler::Fxc { flags } => {
                out.push(0);
                out.extend_from_slice(&flags.to_le_bytes());
            }
            ShaderCompiler::Dxc { version, options } => {
                out.push(1);
                out.extend_from_slice(&version.major.to_le_bytes());
                out.extend_from_slice(&version.minor.to_le_bytes());
                out.push(u8::from(options.debug_info));
                out.push(u8::from(options.sixteen_bit_types));
            }
        }
        for field in [self.target_profile, self.entry_point, self.source] {
            out.extend_from_slice(&(field.len() as u64).to_le_bytes());
            out.extend_from_slice(field.as_bytes());
        }
        out
    }
}

/// Bytecode storage that outlives the process, supplied by the embedder.
///
/// The backend calls it from any thread that creates a pipeline, possibly
/// from several at once.
pub trait ShaderBlobStore: Send + Sync {
    /// The bytecode stored for a request with this request's identity.
    ///
    /// It must be exactly the bytes given to [`store`](Self::store) for that
    /// identity, or `None`. The backend hands the bytes to D3D12 as they are,
    /// so a store that can lose or damage data must check them, for example
    /// against a digest it saved beside them.
    fn load(&self, request: &ShaderBlobRequest<'_>) -> Option<Vec<u8>>;

    /// Keep BYTECODE, which the backend compiled for REQUEST. A failure is the
    /// store's to report; the backend already has the bytecode.
    fn store(&self, request: &ShaderBlobRequest<'_>, bytecode: &[u8]);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fxc(source: &str) -> ShaderBlobRequest<'_> {
        ShaderBlobRequest {
            compiler: ShaderCompiler::Fxc { flags: 0x800 },
            target_profile: "ps_5_1",
            entry_point: "fs_main",
            source,
        }
    }

    #[test]
    fn every_field_changes_the_identity() {
        let base = fxc("float4 main() : SV_Target { return 0; }");
        let identity = base.identity();
        let variants = [
            ShaderBlobRequest {
                compiler: ShaderCompiler::Fxc { flags: 0x801 },
                ..base
            },
            ShaderBlobRequest {
                compiler: ShaderCompiler::Dxc {
                    version: DxcVersion { major: 1, minor: 8 },
                    options: DxcOptions {
                        debug_info: false,
                        sixteen_bit_types: false,
                    },
                },
                ..base
            },
            ShaderBlobRequest {
                target_profile: "vs_5_1",
                ..base
            },
            ShaderBlobRequest {
                entry_point: "vs_main",
                ..base
            },
            fxc("float4 main() : SV_Target { return 1; }"),
        ];
        for variant in variants {
            assert_ne!(variant.identity(), identity, "{variant:?}");
        }
        assert_eq!(base.identity(), identity);
    }

    #[test]
    fn dxc_options_and_version_change_the_identity() {
        let dxc = |major, minor, debug_info, sixteen_bit_types| ShaderBlobRequest {
            compiler: ShaderCompiler::Dxc {
                version: DxcVersion { major, minor },
                options: DxcOptions {
                    debug_info,
                    sixteen_bit_types,
                },
            },
            ..fxc("x")
        };
        let identities = [
            dxc(1, 8, false, false).identity(),
            dxc(1, 9, false, false).identity(),
            dxc(2, 8, false, false).identity(),
            dxc(1, 8, true, false).identity(),
            dxc(1, 8, false, true).identity(),
        ];
        for (i, a) in identities.iter().enumerate() {
            for b in &identities[i + 1..] {
                assert_ne!(a, b);
            }
        }
    }

    /// Length prefixes keep a byte from moving between fields unnoticed.
    #[test]
    fn field_boundaries_are_part_of_the_identity() {
        let a = ShaderBlobRequest {
            entry_point: "fs_mainx",
            ..fxc("y")
        };
        let b = ShaderBlobRequest {
            entry_point: "fs_main",
            ..fxc("xy")
        };
        assert_ne!(a.identity(), b.identity());
    }
}
