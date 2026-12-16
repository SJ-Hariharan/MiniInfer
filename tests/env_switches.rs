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

    // E53: MININFER_CUDA_DECODE_SPLITS (auto|unset|empty = auto since s24; tiles = E36 grid; count).
    #[cfg(feature = "cuda")]
    {
        use mininfer::cuda_decode::DecodeSplits as S;
        assert_eq!(S::parse(None).unwrap(), S::Auto);
        assert_eq!(S::parse(Some("")).unwrap(), S::Auto);
        assert_eq!(S::parse(Some("tiles")).unwrap(), S::Tiles);
        assert_eq!(S::parse(Some("auto")).unwrap(), S::Auto);
        assert_eq!(S::parse(Some("48")).unwrap(), S::Fixed(48));
        for bad in ["0", "-3", "Auto", "many"] {
            assert!(S::parse(Some(bad)).is_err(), "{bad} must be rejected");
        }
        S::set_override(Some(S::Fixed(7)));
        assert_eq!(
            with_var("MININFER_CUDA_DECODE_SPLITS", Some("auto"), S::from_env).unwrap(),
            S::Fixed(7)
        );
        S::set_override(None);
        assert_eq!(
            with_var("MININFER_CUDA_DECODE_SPLITS", Some("auto"), S::from_env).unwrap(),
            S::Auto
        );
        assert_eq!(S::Fixed(7).label(), "7");
        // E55: MININFER_CUDA_DECODE_LOADS (stream; anything else = prefetch, the default since s25).
        use mininfer::cuda_decode::DecodeLoads as L;
        L::set_override(None);
        let v = "MININFER_CUDA_DECODE_LOADS";
        assert_eq!(with_var(v, None, L::from_env), L::Prefetch);
        assert_eq!(with_var(v, Some("stream"), L::from_env), L::Stream);
        assert_eq!(with_var(v, Some("Stream"), L::from_env), L::Prefetch);
        L::set_override(Some(L::Stream));
        assert_eq!(with_var(v, Some("prefetch"), L::from_env), L::Stream);
        L::set_override(None);
    }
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

        // E50/E51: MININFER_CUDA_FLASH (v1 = E34's flash prefill; anything else = v2, the default).
        use mininfer::cuda_decode::FlashKernel;
        let v = "MININFER_CUDA_FLASH";
        FlashKernel::set_override(None);
        assert_eq!(with_var(v, None, FlashKernel::from_env), FlashKernel::V2);
        assert_eq!(
            with_var(v, Some("v2"), FlashKernel::from_env),
            FlashKernel::V2
        );
        assert_eq!(
            with_var(v, Some("v1"), FlashKernel::from_env),
            FlashKernel::V1
        );
        assert_eq!(
            with_var(v, Some("V1"), FlashKernel::from_env),
            FlashKernel::V2
        );
        FlashKernel::set_override(Some(FlashKernel::V1));
        assert_eq!(with_var(v, None, FlashKernel::from_env), FlashKernel::V1);
        FlashKernel::set_override(None);
    }
}
