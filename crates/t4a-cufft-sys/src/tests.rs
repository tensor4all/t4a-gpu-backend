use super::*;

#[test]
fn missing_library_names_the_attempts() {
    // Cargo.toml is a file, not a directory, so neither child can exist.
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
    let paths =
        ["missing-first.so", "missing-second.so"].map(|name| manifest.join(name).into_os_string());
    // SAFETY: neither path can be opened.
    let Err(err) = (unsafe { Cufft::open(paths.clone()) }) else {
        panic!("invalid paths loaded a library");
    };
    let message = err.to_string();
    assert!(message.contains("could not load cuFFT"));
    assert!(message.contains("missing-first"));
    assert!(message.contains("missing-second"));
    let LoadError::Library { attempts } = err else {
        panic!("expected a library-open error");
    };
    assert!(attempts.iter().map(|(path, _)| path).eq(paths.iter()));
}

#[test]
fn maps_status_and_preserves_unknown_codes() {
    assert_eq!(check("cufftCreate", 0), Ok(()));
    for (code, name) in [
        (1, "CUFFT_INVALID_PLAN"),
        (6, "CUFFT_EXEC_FAILED"),
        (13, "CUFFT_NO_WORKSPACE"),
        (19, "CUFFT_NVJITLINK_FAILURE"),
        (999, "unknown cuFFT status"),
    ] {
        let error = check("cufftMakePlanMany64", code).unwrap_err();
        assert_eq!(error.status, code);
        assert_eq!(
            error.to_string(),
            format!("cufftMakePlanMany64 failed with status {code} ({name})")
        );
    }
}

#[test]
fn descriptor_layout_keeps_rank_one_arrays_and_64_bit_offsets() {
    let large = i64::from(i32::MAX) + 1;
    let desc = CufftPlanDescriptor {
        n: [16],
        inembed: [32],
        onembed: [9],
        istride: 2,
        idist: large,
        ostride: 1,
        odist: 9,
        kind: CUFFT_R2C,
        batch: 2,
    };
    for axis in [&desc.n, &desc.inembed, &desc.onembed] {
        assert_eq!(std::mem::size_of_val(axis), 8);
        assert_eq!(axis.len(), 1);
    }
    // Last input element and last output bin of the second transform.
    assert_eq!(desc.idist + (desc.n[0] - 1) * desc.istride, large + 30);
    assert_eq!(desc.odist + (desc.onembed[0] - 1) * desc.ostride, 17);
}

#[test]
#[ignore = "requires an NVIDIA A100, CUDA driver and cuFFT"]
fn a100_create_plan() -> Result<(), Box<dyn std::error::Error>> {
    // SAFETY: the smoke-test host must provide a trusted vendor library.
    let api = unsafe { Cufft::load() }?;
    let mut plan = 0;
    let mut d = CufftPlanDescriptor {
        n: [16],
        inembed: [16],
        onembed: [16],
        istride: 1,
        idist: 16,
        ostride: 1,
        odist: 16,
        kind: CUFFT_C2C,
        batch: 2,
    };
    let mut bytes = 0;
    // SAFETY: the host has a usable CUDA device; output pointers are writable,
    // and the live handle and rank-one arrays describe a small contiguous plan.
    unsafe {
        check("cufftCreate", (api.create)(&mut plan))?;
        let status = (api.make_plan_many_64)(
            plan,
            1,
            d.n.as_mut_ptr(),
            d.inembed.as_mut_ptr(),
            d.istride,
            d.idist,
            d.onembed.as_mut_ptr(),
            d.ostride,
            d.odist,
            d.kind,
            d.batch,
            &mut bytes,
        );
        let destroy = (api.destroy)(plan);
        check("cufftMakePlanMany64", status)?;
        check("cufftDestroy", destroy)?;
    }
    Ok(())
}
