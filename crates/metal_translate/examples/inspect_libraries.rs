use metal_translate::{
    FunctionConstantValues, PassPipeline, TargetProfile,
    air::{AirInput, parse_air},
    emit_spirv, metallib_airs, metallib_module_functions, specialize,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args_os().nth(1).ok_or("expected an input file")?;
    let bytes = std::fs::read(path)?;
    let limit = std::env::args()
        .nth(2)
        .map(|s| s.parse())
        .transpose()?
        .unwrap_or(10usize);
    // Report what a device with 64-bit integer support would accept; that is
    // the common desktop Vulkan profile.
    let target = TargetProfile {
        shader_int8: true,
        shader_int64: true,
        storage_buffer8_bit_access: true,
        shader_storage_image_write_without_format: true,
        variable_pointers_storage_buffer: true,
        variable_pointers: true,
        demote_to_helper_invocation: true,
        ..TargetProfile::vulkan_1_3()
    };
    for (ordinal, offset) in bytes
        .windows(4)
        .enumerate()
        .filter_map(|(i, w)| (w == b"MTLB").then_some(i))
        .take(limit)
        .enumerate()
    {
        let airs = match metallib_airs(&bytes[offset..]) {
            Ok(airs) => airs,
            Err(error) => {
                println!("{ordinal} at {offset}: {error}");
                continue;
            }
        };
        let mod_names = metallib_module_functions(&bytes[offset..]).ok();
        for (mod_idx, air) in airs.into_iter().enumerate() {
            if let Some(directory) = std::env::var_os("ROSEMARY_AIR_OUT") {
                let path = std::path::Path::new(&directory).join(format!("{ordinal}-{mod_idx}.bc"));
                let _ = std::fs::write(path, air);
            }
            let names = mod_names
                .as_ref()
                .and_then(|v| v.get(mod_idx))
                .cloned()
                .unwrap_or_default();
            let result = parse_air(AirInput::Bitcode(air)).and_then(|mut module| {
                specialize(&mut module, &FunctionConstantValues::new())?;
                PassPipeline::from_env().run(&mut module)?;
                Ok(module)
            });
            match result {
                Ok(module) => {
                    let entries = module
                        .entries
                        .iter()
                        .map(|entry| module.functions[entry.function].name.as_str())
                        .collect::<Vec<_>>();
                    match emit_spirv(&module, &target) {
                        Ok(library) => {
                            println!(
                                "{ordinal}#{mod_idx} ({entries:?}): OK {:?}",
                                library
                                    .entries
                                    .iter()
                                    .map(|entry| (entry.stage, entry.words.len()))
                                    .collect::<Vec<_>>()
                            )
                        }
                        Err(error) => println!("{ordinal}#{mod_idx} ({entries:?}): EMIT ERR {error}"),
                    }
                }
                Err(error) => println!("{ordinal}#{mod_idx} ({names:?}): PARSE ERR {error}"),
            }
        }
    }
    Ok(())
}
