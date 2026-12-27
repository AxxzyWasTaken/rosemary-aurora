use super::store::{base_directory_from, prune};
use super::*;

use crate::ir::Stage;

/// A directory of this test's own, removed when the test ends.
struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "metal-translate-cache-{}-{name}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("scratch directory");
        Self(path)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        flush();
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn library() -> TranslatedLibrary {
    TranslatedLibrary {
        rejected: vec![crate::RejectedEntry {
            name: "kernel_untranslatable".to_owned(),
            reason: "AirSyntax: unsupported statement".to_owned(),
        }],
        function_constants: vec![FunctionConstantInfo {
            index: 3,
            name: "useFog".to_owned(),
            encoding: "b".to_owned(),
        }],
        function_reflection: vec![FunctionReflection {
            name: "kernel_store_const".to_owned(),
            stage: Stage::Kernel,
            constants: vec![FunctionConstantInfo {
                index: 3,
                name: "useFog".to_owned(),
                encoding: "b".to_owned(),
            }],
            entry: Some(0),
        }],
        entries: vec![
            EntryArtifact {
                name: "kernel_store_const".to_owned(),
                stage: Stage::Kernel,
                words: vec![0x0723_0203, 1, 2, 3, u32::MAX],
                resources: vec![
                    ResourceBinding {
                        stage: Stage::Kernel,
                        kind: ResourceKind::Buffer,
                        metal_index: 0,
                        descriptor_set: 0,
                        binding: 0,
                        count: 1,
                        access: Access::ReadWrite,
                        sampled: false,
                        texel_buffer: false,
                        inline_sampler: None,
                        argument_offset: Some(16),
                    },
                    ResourceBinding {
                        stage: Stage::Fragment,
                        kind: ResourceKind::Texture,
                        metal_index: 3,
                        descriptor_set: 1,
                        binding: 515,
                        count: 1,
                        access: Access::Sample,
                        sampled: true,
                        texel_buffer: false,
                        inline_sampler: None,
                        argument_offset: None,
                    },
                ],
                required: RequiredFeatures {
                    capabilities: vec!["Shader".to_owned(), "VariablePointers".to_owned()],
                    extensions: vec![],
                },
                vertex_inputs: vec![StageVariable {
                    name: "position".to_owned(),
                    location: 2,
                    data_type: 6,
                }],
                varyings: Vec::new(),
            },
            EntryArtifact {
                name: String::new(),
                stage: Stage::Vertex,
                words: vec![],
                resources: vec![],
                required: RequiredFeatures {
                    capabilities: vec![],
                    extensions: vec!["SPV_KHR_variable_pointers".to_owned()],
                },
                vertex_inputs: Vec::new(),
                varyings: Vec::new(),
            },
        ],
    }
}

/// The narrowest MSL the frontend accepts, so a test can translate.
const SOURCE: &str = "kernel void clear(device uint* output [[buffer(3)]]) { output[0] = 42; }";

#[test]
fn an_entry_round_trips_through_its_file_encoding() {
    let key = [0x5a; 32];
    let encoded = encode(&key, &library());
    assert_eq!(decode(&encoded, &key), Some(library()));
}

#[test]
fn source_cache_hit_reflects_and_specializes_without_reparsing() {
    let scratch = Scratch::new("source-reflection");
    let root = Some(scratch.0.as_path());
    let source = "constant uint width [[function_constant(3)]];
        fragment float4 required_width() { return float4(float(width)); }
        fragment float4 independent() { return float4(1.0); }";
    let target = TargetProfile::vulkan_1_3();
    let passes = PassPipeline::default();
    let load = || {
        let (library, source) = MslSource::load_in(root, source, &[], &target, &passes).unwrap();
        (library, source.unwrap())
    };
    let (cold, first) = load();
    assert_eq!(cold.entries.len(), 1);
    assert_eq!(cold.function_reflection[0].name, "required_width");
    assert_eq!(cold.function_reflection[0].entry, None);
    assert_eq!(cold.function_reflection[0].constants[0].name, "width");
    assert_eq!(cold.function_reflection[1].entry, Some(0));
    assert!(cold.function_reflection[1].constants.is_empty());

    let mut values = FunctionConstantValues::new();
    values
        .set_index(3, crate::MTL_DATA_TYPE_UINT, &5u32.to_le_bytes())
        .unwrap();
    let specialized = first
        .specialize_in(root, &target, &passes, &values)
        .unwrap();
    assert!(
        specialized
            .entries
            .iter()
            .any(|entry| entry.name == "required_width")
    );
    flush();

    let (warm, second) = load();
    assert_eq!(warm, cold);
    assert_eq!(
        second
            .specialize_in(root, &target, &passes, &values)
            .unwrap(),
        specialized
    );
    assert!(
        second.template.get().is_none(),
        "cache hits must not parse the template"
    );

    values
        .set_index(3, crate::MTL_DATA_TYPE_UINT, &7u32.to_le_bytes())
        .unwrap();
    assert_ne!(
        second
            .specialize_in(root, &target, &passes, &values)
            .unwrap(),
        specialized
    );
    assert!(
        second.template.get().is_some(),
        "new values must compile a variant"
    );
}

#[test]
fn a_corrupt_or_foreign_entry_decodes_to_nothing() {
    let key = [0x5a; 32];
    let encoded = encode(&key, &library());

    assert_eq!(decode(&encoded, &[0x5b; 32]), None, "another key's entry");
    assert_eq!(decode(&encoded[..encoded.len() - 1], &key), None, "cut off");
    assert_eq!(decode(&[], &key), None, "empty");

    let mut trailing = encoded.clone();
    trailing.push(0);
    assert_eq!(decode(&trailing, &key), None, "trailing bytes");

    let mut flipped = encoded.clone();
    *flipped.last_mut().expect("a payload") ^= 0xff;
    assert_eq!(decode(&flipped, &key), None, "a flipped payload bit");

    let mut magic = encoded;
    magic[0] = b'X';
    assert_eq!(decode(&magic, &key), None, "another container");
}

#[test]
fn a_key_covers_the_input_the_target_the_frontend_and_the_passes() {
    let target = TargetProfile::vulkan_1_3();
    let base = key(
        Frontend::AirBitcode,
        b"air",
        &target,
        &PassPipeline::default(),
        &FunctionConstantValues::new(),
    );

    assert_ne!(
        base,
        key(
            Frontend::AirBitcode,
            b"air2",
            &target,
            &PassPipeline::default(),
            &FunctionConstantValues::new(),
        )
    );
    assert_ne!(
        base,
        key(
            Frontend::AirText,
            b"air",
            &target,
            &PassPipeline::default(),
            &FunctionConstantValues::new()
        )
    );
    assert_ne!(
        base,
        key(
            Frontend::Msl,
            b"air",
            &target,
            &PassPipeline::default(),
            &FunctionConstantValues::new()
        )
    );
    let mut wider = TargetProfile::vulkan_1_3();
    wider.variable_pointers = true;
    assert_ne!(
        base,
        key(
            Frontend::AirBitcode,
            b"air",
            &wider,
            &PassPipeline::default(),
            &FunctionConstantValues::new(),
        )
    );

    let mut int64 = TargetProfile::vulkan_1_3();
    int64.shader_int64 = true;
    assert_ne!(
        base,
        key(
            Frontend::AirBitcode,
            b"air",
            &int64,
            &PassPipeline::default(),
            &FunctionConstantValues::new(),
        )
    );

    let mut demote = TargetProfile::vulkan_1_3();
    demote.demote_to_helper_invocation = true;
    assert_ne!(
        base,
        key(
            Frontend::AirBitcode,
            b"air",
            &demote,
            &PassPipeline::default(),
            &FunctionConstantValues::new(),
        )
    );

    let unoptimized = key(
        Frontend::AirBitcode,
        b"air",
        &target,
        &PassPipeline::none(),
        &FunctionConstantValues::new(),
    );
    assert_ne!(base, unoptimized, "the passes a translation runs");
    let mut fog = FunctionConstantValues::new();
    fog.set_index(0, 53, &[1]).expect("a bool");
    assert_ne!(
        base,
        key(
            Frontend::AirBitcode,
            b"air",
            &target,
            &PassPipeline::default(),
            &fog
        ),
        "the function constant values",
    );
    let folded = PassPipeline::new([crate::Pass::FoldConstants]);
    assert_ne!(
        base,
        key(
            Frontend::AirBitcode,
            b"air",
            &target,
            &folded,
            &FunctionConstantValues::new()
        )
    );
    assert_ne!(
        unoptimized,
        key(
            Frontend::AirBitcode,
            b"air",
            &target,
            &folded,
            &FunctionConstantValues::new()
        )
    );

    assert_eq!(
        base,
        key(
            Frontend::AirBitcode,
            b"air",
            &target,
            &PassPipeline::default(),
            &FunctionConstantValues::new(),
        ),
        "stable"
    );
}

#[test]
fn a_second_translation_of_the_same_source_comes_from_the_cache() {
    let scratch = Scratch::new("hit");
    let target = TargetProfile::vulkan_1_3();
    let translate = || crate::translate_msl_with(SOURCE, &target, &PassPipeline::default());

    let first = cached_in(
        &scratch.0,
        Frontend::Msl,
        SOURCE.as_bytes(),
        &target,
        &PassPipeline::default(),
        &FunctionConstantValues::new(),
        translate,
    )
    .expect("the MSL frontend accepts this kernel");

    let mut translated_again = false;
    let second = cached_in(
        &scratch.0,
        Frontend::Msl,
        SOURCE.as_bytes(),
        &target,
        &PassPipeline::default(),
        &FunctionConstantValues::new(),
        || {
            translated_again = true;
            translate()
        },
    )
    .expect("a cached library");

    assert_eq!(first, second);
    assert!(!translated_again, "the second call retranslated");
}

#[test]
fn a_damaged_entry_is_replaced_rather_than_trusted() {
    let scratch = Scratch::new("damaged");
    let target = TargetProfile::vulkan_1_3();
    let translate = || crate::translate_msl_with(SOURCE, &target, &PassPipeline::default());
    let key = key(
        Frontend::Msl,
        SOURCE.as_bytes(),
        &target,
        &PassPipeline::default(),
        &FunctionConstantValues::new(),
    );
    let path = entry_path(&scratch.0, &key);

    let expected = cached_in(
        &scratch.0,
        Frontend::Msl,
        SOURCE.as_bytes(),
        &target,
        &PassPipeline::default(),
        &FunctionConstantValues::new(),
        translate,
    )
    .expect("the MSL frontend accepts this kernel");
    flush();
    std::fs::write(&path, b"not a shader cache entry").expect("damage the entry");

    let recovered = cached_in(
        &scratch.0,
        Frontend::Msl,
        SOURCE.as_bytes(),
        &target,
        &PassPipeline::default(),
        &FunctionConstantValues::new(),
        translate,
    )
    .expect("a retranslated library");
    flush();
    assert_eq!(expected, recovered);
    assert!(path.exists(), "the entry was not written again");
    assert_eq!(
        decode(&std::fs::read(&path).expect("the entry"), &key),
        Some(expected)
    );
}

#[test]
fn a_translation_failure_is_not_cached() {
    let scratch = Scratch::new("failure");
    let target = TargetProfile::vulkan_1_3();
    let source = "this is not Metal shading language";
    let key = key(
        Frontend::Msl,
        source.as_bytes(),
        &target,
        &PassPipeline::default(),
        &FunctionConstantValues::new(),
    );

    assert!(
        cached_in(
            &scratch.0,
            Frontend::Msl,
            source.as_bytes(),
            &target,
            &PassPipeline::default(),
            &FunctionConstantValues::new(),
            || { crate::translate_msl_with(source, &target, &PassPipeline::default()) }
        )
        .is_err()
    );
    assert!(!entry_path(&scratch.0, &key).exists());
}

#[test]
fn flush_finishes_an_asynchronous_write() {
    let scratch = Scratch::new("flush");
    let key = [0x7b; 32];
    let path = entry_path(&scratch.0, &key);
    let expected = library();

    queue_entry(path.clone(), key, &expected);
    flush();

    assert_eq!(read_entry(&path, &key), Some(expected));
    let temporary_files = std::fs::read_dir(path.parent().expect("entry directory"))
        .expect("entry directory")
        .flatten()
        .filter(|entry| entry.file_name().to_string_lossy().ends_with(".tmp"))
        .count();
    assert_eq!(temporary_files, 0);
}

#[test]
fn the_cache_directory_follows_the_environment() {
    let named = base_directory_from(Some("/named".into()), None, None);
    assert_eq!(named, Some(PathBuf::from("/named")));

    for disabled in ["", "0", "off"] {
        assert_eq!(base_directory_from(Some(disabled.into()), None, None), None);
    }

    assert_eq!(
        base_directory_from(None, Some("/xdg".into()), Some("/home/user".into())),
        Some(PathBuf::from("/xdg/rosemary/metal-shaders")),
    );
    assert_eq!(
        base_directory_from(None, Some("".into()), Some("/home/user".into())),
        Some(PathBuf::from("/home/user/.cache/rosemary/metal-shaders")),
    );
    assert_eq!(base_directory_from(None, None, None), None);
}

#[test]
fn pruning_removes_other_builds_and_nothing_else() {
    let scratch = Scratch::new("prune");
    let version = &CACHE_VERSION[..16];
    let other = "0123456789abcdef";
    for name in [version, other, "notes", "0123456789abcdefff"] {
        std::fs::create_dir_all(scratch.0.join(name)).expect("a version directory");
    }
    std::fs::write(scratch.0.join("README"), b"kept").expect("a file");

    prune(&scratch.0, version);

    assert!(scratch.0.join(version).exists(), "this build's entries");
    assert!(!scratch.0.join(other).exists(), "another build's entries");
    assert!(scratch.0.join("notes").exists(), "not a version directory");
    assert!(scratch.0.join("0123456789abcdefff").exists(), "too long");
    assert!(scratch.0.join("README").exists(), "not a directory");
}

/// The version is a digest of this crate's own files, so it must be a
/// full SHA-256 in hexadecimal or the directory name below is wrong.
#[test]
fn the_cache_version_is_a_digest() {
    assert_eq!(CACHE_VERSION.len(), 64);
    assert!(CACHE_VERSION.bytes().all(|byte| byte.is_ascii_hexdigit()));
}

#[test]
fn msl_input_digest_never_collides_macros_with_source_text() {
    let macros = vec![("FOO".to_owned(), "1".to_owned())];
    // Crafted source containing the old framing pattern must not collide with
    // actual macros.
    let crafted = "\x03\x00\x00\x00\x00\x00\x00\x00FOO\x01\x00\x00\x00\x00\x00\x00\x001\x00macros\x00kernel void k() {}";
    assert_ne!(
        msl_input_digest("kernel void k() {}", &macros),
        msl_input_digest(crafted, &[]),
    );
    // Different macro splits must also stay distinct.
    assert_ne!(
        msl_input_digest("k", &[("AB".to_owned(), "C".to_owned())]),
        msl_input_digest("k", &[("A".to_owned(), "BC".to_owned())]),
    );
}

#[test]
fn msl_source_and_specialized_cached_share_the_same_disk_entry() {
    let scratch = Scratch::new("msl-key-parity");
    let root = Some(scratch.0.as_path());
    let source = "constant uint scale [[function_constant(0)]];
        fragment float4 shade() { return float4(float(scale)); }";
    let macros = vec![("EXTRA".to_owned(), "1".to_owned())];
    let target = TargetProfile::vulkan_1_3();
    let passes = PassPipeline::default();
    let mut constants = FunctionConstantValues::new();
    constants
        .set_index(0, crate::MTL_DATA_TYPE_UINT, &9u32.to_le_bytes())
        .unwrap();

    let (_, retained) = MslSource::load_in(root, source, &macros, &target, &passes).unwrap();
    let retained = retained.expect("retained source");
    let from_source = retained
        .specialize_in(root, &target, &passes, &constants)
        .unwrap();
    flush();

    let mut retranslated = false;
    let from_direct = msl_cached(root, source, &macros, &target, &passes, &constants, || {
        retranslated = true;
        crate::translate_msl_specialized(source, &macros, &target, &passes, &constants)
    })
    .unwrap();
    assert!(
        !retranslated,
        "MslSource and msl_cached must share identical cache keys"
    );
    assert_eq!(from_source, from_direct);
}

#[test]
fn concurrent_cold_misses_coalesce_via_singleflight_and_write_atomically() {
    use std::sync::Barrier;
    use std::sync::atomic::AtomicUsize;

    let scratch = Scratch::new("concurrent-singleflight");
    let target = TargetProfile::vulkan_1_3();
    let passes = PassPipeline::default();
    let constants = FunctionConstantValues::new();
    let threads = 8;
    let barrier = Arc::new(Barrier::new(threads));
    let translate_calls = Arc::new(AtomicUsize::new(0));

    let results: Vec<TranslatedLibrary> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(threads);
        for _ in 0..threads {
            let root = scratch.0.as_path();
            let target = &target;
            let passes = &passes;
            let constants = &constants;
            let barrier = Arc::clone(&barrier);
            let translate_calls = Arc::clone(&translate_calls);
            handles.push(scope.spawn(move || {
                barrier.wait();
                msl_cached(Some(root), SOURCE, &[], target, passes, constants, || {
                    translate_calls.fetch_add(1, Ordering::SeqCst);
                    std::thread::sleep(std::time::Duration::from_millis(15));
                    crate::translate_msl_with(SOURCE, target, passes)
                })
                .expect("translation succeeds")
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("worker did not panic"))
            .collect()
    });
    flush();

    assert_eq!(
        translate_calls.load(Ordering::SeqCst),
        1,
        "concurrent misses for the same key should translate exactly once"
    );
    for result in &results[1..] {
        assert_eq!(result, &results[0]);
    }
    let key = key_from_digest(
        Frontend::Msl,
        &msl_input_digest(SOURCE, &[]),
        &target,
        &passes,
        &constants,
    );
    let path = entry_path(&scratch.0, &key);
    assert_eq!(read_entry(&path, &key), Some(results[0].clone()));
    let leftover_tmp = std::fs::read_dir(path.parent().unwrap())
        .unwrap()
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
        .count();
    assert_eq!(leftover_tmp, 0, "atomic rename must leave no .tmp files");
}

#[test]
fn concurrent_reads_and_writes_across_many_shaders_remain_consistent() {
    let scratch = Scratch::new("concurrent-many");
    let target = TargetProfile::vulkan_1_3();
    let passes = PassPipeline::default();
    let constants = FunctionConstantValues::new();
    let sources: Vec<String> = (0..16)
        .map(|i| {
            format!(
                "kernel void clear_{i}(device uint* output [[buffer(0)]]) {{ output[0] = {i}u; }}"
            )
        })
        .collect();

    std::thread::scope(|scope| {
        for worker in 0..6 {
            let root = scratch.0.as_path();
            let sources = &sources;
            let target = &target;
            let passes = &passes;
            let constants = &constants;
            scope.spawn(move || {
                for round in 0..3 {
                    let idx = (worker * 5 + round) % sources.len();
                    let src = &sources[idx];
                    let lib = msl_cached(Some(root), src, &[], target, passes, constants, || {
                        crate::translate_msl_with(src, target, passes)
                    })
                    .expect("translation succeeds");
                    assert_eq!(lib.entries.len(), 1);
                    assert_eq!(lib.entries[0].name, format!("clear_{idx}"));
                }
            });
        }
    });
    flush();

    for (i, src) in sources.iter().enumerate() {
        let key = key_from_digest(
            Frontend::Msl,
            &msl_input_digest(src, &[]),
            &target,
            &passes,
            &constants,
        );
        let path = entry_path(&scratch.0, &key);
        if path.exists() {
            let decoded = read_entry(&path, &key).expect("every written entry must decode cleanly");
            assert_eq!(decoded.entries[0].name, format!("clear_{i}"));
        }
    }
}

#[test]
fn codec_rejects_oversized_stage_variable_count_without_truncating() {
    let key = [0x33; 32];
    let mut base = library();
    base.entries[0].vertex_inputs.clear();
    let encoded = encode(&key, &base);
    // Re-pack a valid payload with a corrupted vertex_inputs count (5000 > 4096)
    // and valid outer checksum to verify decode() rejects instead of silently truncating.
    let mut payload = Vec::new();
    // 1 entry: name "a", stage Kernel, 0 words, 0 resources, 0 caps, 0 exts, 5000 vertex_inputs
    payload.extend_from_slice(&1u32.to_le_bytes()); // entry count
    payload.extend_from_slice(&1u32.to_le_bytes()); // name len
    payload.push(b'a');
    payload.push(2u8); // Stage::Kernel
    payload.extend_from_slice(&0u32.to_le_bytes()); // words
    payload.extend_from_slice(&0u32.to_le_bytes()); // resources
    payload.extend_from_slice(&0u32.to_le_bytes()); // capabilities
    payload.extend_from_slice(&0u32.to_le_bytes()); // extensions
    payload.extend_from_slice(&5000u32.to_le_bytes()); // bogus vertex_inputs count
    let mut framed = Vec::with_capacity(112 + payload.len());
    framed.extend_from_slice(&encoded[..72]); // valid magic, version digest, key
    framed.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    framed.extend_from_slice(&sha256::digest(&payload));
    framed.extend_from_slice(&payload);
    assert_eq!(decode(&framed, &key), None);
}

#[test]
fn singleflight_recovers_if_leader_panics() {
    use std::sync::Barrier;

    let scratch = Scratch::new("singleflight-panic");
    let target = TargetProfile::vulkan_1_3();
    let passes = PassPipeline::default();
    let constants = FunctionConstantValues::new();
    let key = key_from_digest(
        Frontend::Msl,
        &msl_input_digest(SOURCE, &[]),
        &target,
        &passes,
        &constants,
    );
    let path = entry_path(&scratch.0, &key);
    let map_key = (path.clone(), key);
    let leader_ready = Arc::new(Barrier::new(2));
    let panic_now = Arc::new(Barrier::new(2));

    let res = std::thread::scope(|scope| {
        let root = scratch.0.as_path();
        let target = &target;
        let passes = &passes;
        let constants = &constants;
        let leader_ready_a = Arc::clone(&leader_ready);
        let panic_now_a = Arc::clone(&panic_now);
        let leader = scope.spawn(move || {
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = msl_cached(Some(root), SOURCE, &[], target, passes, constants, || {
                    leader_ready_a.wait();
                    panic_now_a.wait();
                    panic!("simulated leader failure");
                });
            }));
        });
        leader_ready.wait();
        let map_key_ref = &map_key;
        let follower = scope.spawn(move || {
            msl_cached(Some(root), SOURCE, &[], target, passes, constants, || {
                crate::translate_msl_with(SOURCE, target, passes)
            })
        });
        // Wait until the follower has cloned the leader's Arc<InFlightEntry>
        // (strong_count >= 3: map + guard + follower), then deterministically
        // trigger the leader's panic with no sleep heuristic.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        let mut attached = false;
        while std::time::Instant::now() < deadline {
            let refs = in_flight_map()
                .lock()
                .unwrap()
                .get(map_key_ref)
                .map(Arc::strong_count)
                .unwrap_or(0);
            if refs >= 3 {
                attached = true;
                break;
            }
            std::thread::yield_now();
        }
        // Always release the leader barrier before asserting so thread::scope
        // can never hang on failure.
        panic_now.wait();
        assert!(attached, "follower did not attach to in-flight entry");
        leader.join().unwrap();
        follower.join().unwrap()
    });
    flush();
    assert!(
        res.is_ok(),
        "waiter must recover and translate after leader panic"
    );
}

#[test]
fn stale_temp_file_does_not_block_cache_write() {
    let scratch = Scratch::new("stale-tmp");
    let key = [0x91; 32];
    let path = entry_path(&scratch.0, &key);
    let dir = path.parent().unwrap();
    std::fs::create_dir_all(dir).unwrap();
    // Seed stale `.pid.N.tmp` files starting from the live counter value so
    // the retry loop is always exercised even after other tests increment it.
    let pid = std::process::id();
    let base = super::store::TEMP_COUNTER.load(Ordering::Relaxed);
    for offset in 0..8 {
        let _ = std::fs::write(dir.join(format!(".{pid}.{}.tmp", base + offset)), b"stale");
    }
    let expected = library();
    queue_entry(path.clone(), key, &expected);
    flush();
    assert_eq!(read_entry(&path, &key), Some(expected));
}
