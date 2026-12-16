//! The documented environment off switches of E36 and E37, read through their real parsing code.
//! One test per process-wide variable, all in this binary's single test so no other test thread
//! reads the environment while it changes.

use mininfer::model::{cpu_prefill_tile_bytes_from_env, CPU_PREFILL_TILE_MB_DEFAULT};

fn with_var<T>(name: &str, value: Option<&str>, f: impl FnOnce() -> T) -> T {
    let old = std::env::var(name).ok();
    match value {
        Some(v) => std::env::set_var(name, v),
        None => std::env::remove_var(name),
    }
    let out = f();
    match old {
        Some(v) => std::env::set_var(name, v),
        None => std::env::remove_var(name),
    }
    out
}

#[test]
fn documented_env_switches_parse_as_documented() {
    // E37: MININFER_CPU_PREFILL_TILE_MB (MiB; 0 = untiled; unset or unparsable = default).
    let v = "MININFER_CPU_PREFILL_TILE_MB";
    let default = CPU_PREFILL_TILE_MB_DEFAULT << 20;
    assert_eq!(with_var(v, None, cpu_prefill_tile_bytes_from_env), default);
    assert_eq!(with_var(v, Some("0"), cpu_prefill_tile_bytes_from_env), 0);
    assert_eq!(
        with_var(v, Some(" 4 "), cpu_prefill_tile_bytes_from_env),
        4 << 20
    );
    assert_eq!(
        with_var(v, Some("lots"), cpu_prefill_tile_bytes_from_env),
        default
    );
    assert_eq!(
        with_var(v, Some("-1"), cpu_prefill_tile_bytes_from_env),
        default
    );

    // E36: MININFER_CUDA_DECODE_ATTN (scalar|off = scalar kernels; anything else = vec).
    #[cfg(feature = "cuda")]
    {
        use mininfer::cuda_decode::DecodeAttnMode;
        let v = "MININFER_CUDA_DECODE_ATTN";
        DecodeAttnMode::set_override(None);
        assert_eq!(
            with_var(v, None, DecodeAttnMode::from_env),
            DecodeAttnMode::Vec
        );
        assert_eq!(
            with_var(v, Some("scalar"), DecodeAttnMode::from_env),
            DecodeAttnMode::Scalar
        );
        assert_eq!(
            with_var(v, Some("off"), DecodeAttnMode::from_env),
            DecodeAttnMode::Scalar
        );
        assert_eq!(
            with_var(v, Some("vec"), DecodeAttnMode::from_env),
            DecodeAttnMode::Vec
        );
        // The in-process override wins over the environment.
        DecodeAttnMode::set_override(Some(DecodeAttnMode::Vec));
        assert_eq!(
            with_var(v, Some("scalar"), DecodeAttnMode::from_env),
            DecodeAttnMode::Vec
        );
        DecodeAttnMode::set_override(None);

        // E50: MININFER_CUDA_FLASH (v2 = flash prefill v2; anything else = v1).
        use mininfer::cuda_decode::FlashKernel;
        let v = "MININFER_CUDA_FLASH";
        FlashKernel::set_override(None);
        assert_eq!(with_var(v, None, FlashKernel::from_env), FlashKernel::V1);
        assert_eq!(
            with_var(v, Some("v2"), FlashKernel::from_env),
            FlashKernel::V2
        );
        assert_eq!(
            with_var(v, Some("v1"), FlashKernel::from_env),
            FlashKernel::V1
        );
        assert_eq!(
            with_var(v, Some("V2"), FlashKernel::from_env),
            FlashKernel::V1
        );
        FlashKernel::set_override(Some(FlashKernel::V2));
        assert_eq!(
            with_var(v, Some("v1"), FlashKernel::from_env),
            FlashKernel::V2
        );
        FlashKernel::set_override(None);
    }
}
