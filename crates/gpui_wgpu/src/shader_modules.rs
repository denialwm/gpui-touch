//! The shader modules pipelines are made of: on a Vulkan device that takes
//! SPIR-V as is, the modules `build.rs` wrote, one per entry point; on any
//! other, the WGSL for wgpu to translate.

use std::{borrow::Cow, cell::OnceCell};

mod spirv {
    include!(concat!(env!("OUT_DIR"), "/spirv.rs"));
}
pub(crate) use spirv::*;

pub(crate) enum ShaderModules {
    Wgsl(wgpu::ShaderModule),
    /// Each entry point's module, made when a pipeline first asks for it: a
    /// variant holds more entry points than its pipelines use.
    SpirV {
        device: wgpu::Device,
        label: String,
        modules: Vec<(
            &'static str,
            [u32; 3],
            &'static [u32],
            OnceCell<wgpu::ShaderModule>,
        )>,
    },
}

impl ShaderModules {
    /// `wgsl` and `spirv` must be the same shaders: one variant from
    /// `build.rs` and the WGSL it was written from.
    pub(crate) fn new(
        device: &wgpu::Device,
        label: &str,
        wgsl: &'static str,
        spirv: &'static [(&'static str, [u32; 3], &'static [u32])],
    ) -> Self {
        if !device
            .features()
            .contains(wgpu::Features::PASSTHROUGH_SHADERS)
        {
            return Self::Wgsl(device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(wgsl.into()),
            }));
        }
        Self::SpirV {
            device: device.clone(),
            label: label.to_owned(),
            modules: spirv
                .iter()
                .map(|&(entry_point, wg, words)| (entry_point, wg, words, OnceCell::new()))
                .collect(),
        }
    }

    /// The module holding `entry_point`.
    pub(crate) fn get(&self, entry_point: &str) -> &wgpu::ShaderModule {
        match self {
            Self::Wgsl(module) => module,
            Self::SpirV {
                device,
                label,
                modules,
            } => {
                let (name, wg, words, module) = modules
                    .iter()
                    .find(|(name, _, _, _)| *name == entry_point)
                    .unwrap_or_else(|| panic!("no shader entry point {entry_point}"));
                module.get_or_init(|| {
                    // SAFETY: naga wrote and validated this module from the
                    // WGSL of the variant, as wgpu would have.
                    unsafe {
                        device.create_shader_module_passthrough(
                            wgpu::ShaderModuleDescriptorPassthrough {
                                label: Some(&format!("{label}_{name}")),
                                // wgpu finds a pipeline's entry points here.
                                entry_points: Cow::Owned(vec![wgpu::PassthroughShaderEntryPoint {
                                    name: Cow::Borrowed(name),
                                    workgroup_size: (wg[0], wg[1], wg[2]),
                                }]),
                                spirv: Some(Cow::Borrowed(words)),
                                ..Default::default()
                            },
                        )
                    }
                })
            }
        }
    }
}
