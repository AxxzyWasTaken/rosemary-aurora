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
    // Report what a Vulkan 1.3 desktop / Apple Silicon (Honeykrisp) device
    // accepts, including 8/16/64-bit integer and fp16 storage/IO capabilities.
    let target = TargetProfile {
        shader_int8: true,
        shader_int16: true,
        shader_int64: true,
        shader_float16: true,
        storage_buffer8_bit_access: true,
        uniform_and_storage_buffer8_bit_access: true,
        storage_buffer16_bit_access: true,
        uniform_and_storage_buffer16_bit_access: true,
        storage_input_output16: true,
        shader_storage_image_read_without_format: true,
        shader_storage_image_write_without_format: true,
        variable_pointers_storage_buffer: true,
        variable_pointers: true,
        demote_to_helper_invocation: true,
        group_non_uniform: true,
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
                            if let Some(directory) = std::env::var_os("ROSEMARY_SPIRV_OUT") {
                                let _ = std::fs::create_dir_all(&directory);
                                for (entry_idx, entry) in library.entries.iter().enumerate() {
                                    let bytes: Vec<u8> = entry
                                        .words
                                        .iter()
                                        .flat_map(|w| w.to_le_bytes())
                                        .collect();
                                    let path = std::path::Path::new(&directory).join(format!(
                                        "{ordinal}-{mod_idx}-{entry_idx}-{}.spv",
                                        entry.name.replace('/', "_")
                                    ));
                                    let _ = std::fs::write(path, bytes);
                                }
                            }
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
