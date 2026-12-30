use std::fs;

use noesis::{decode_binary, emit_noe, encode_binary, parse_noe, NoesisVm, Value};

/// Exact reference port of Jiayi Weng's `365b.py` Unitree Dex5-S 22-joint × 8-pose
/// pen-spinning policy (`Trinkle23897/beating-neural-nets/unitree/365b.py`).
fn weng_python_reference_365b(eye: &[f64; 6]) -> Vec<Vec<f64>> {
    const TABLE: &str = "Æ«x¤sUɡų|Ŧ®kbLYrZ2S<ûS>9:.=^QU78nŬng%UJYC<7/827;4KtŤ`_dEţ4);X-1F3+IPCVA@ÇżƀŻ|gwų|šbjw[bL^ 55PG7V,\"D?=`HbŲ~`Ű£ƁŸbfFgeq}ŧpO=ÛE?[?8K.5IL@K<%4$ý%EÔá/c]\";AI8ɡŬqŹuq¢ŰR0viX?![ìfohq#Èä";
    let chars: Vec<char> = TABLE.chars().collect();
    assert_eq!(chars.len(), 176);

    // Python complex power trick: `((e[3] + 1j * e[4]) ** 1e-6).imag`
    // For z = r * exp(i * theta), Im(z^eps) = r^eps * sin(eps * theta)
    let r = (eye[3] * eye[3] + eye[4] * eye[4]).sqrt();
    let theta = eye[4].atan2(eye[3]);
    let eps = 1e-6_f64;
    let imag = r.powf(eps) * (eps * theta).sin();

    let mut loop_ticks = Vec::with_capacity(48);
    for i in 0..48 {
        let raw_phase = imag * -15_278_875.0 - 139.94 * eye[2] + 18.299 + (i as f64);
        let mut wrapped = raw_phase.rem_euclid(48.0);
        if wrapped >= 48.0 {
            wrapped = 0.0;
        }
        let pose = (wrapped / 6.0).floor() as usize;
        let mut angles = Vec::with_capacity(22);
        for j in 0..22 {
            let c = chars[j * 8 + pose] as u32;
            let angle = (((c + 26) % 226) as f64 - 127.0) * 0.014;
            angles.push(angle);
        }
        loop_ticks.push(angles);
    }
    loop_ticks
}

#[test]
fn dex_pen_spin_matches_weng_365b_across_256_drops_and_beats_byte_size() {
    let src = fs::read_to_string("examples/dex_pen_spin.noe")
        .expect("examples/dex_pen_spin.noe must exist");
    let module = parse_noe(&src).expect("dex_pen_spin.noe must parse");

    // 1. Even in pure 7-bit ASCII `.noe` form, Noesis is smaller than 365b.py (365 bytes)!
    let canonical = emit_noe(&module);
    assert!(
        canonical.len() < 365,
        "expected canonical .noe ({}) < 365 bytes",
        canonical.len()
    );

    // 2. Compiled `.noeb` binary capsule must be <= 230 bytes (>37% smaller than 365b.py)
    //    and round-trip 100% bit-for-bit losslessly!
    let packed = encode_binary(&module);
    assert!(
        packed.len() <= 230,
        "expected .noeb binary capsule ({}) <= 230 bytes",
        packed.len()
    );
    let unpacked = decode_binary(&packed).expect("binary capsule must decode");
    assert_eq!(
        module, unpacked,
        "binary capsule round-trip must be 100% lossless"
    );

    // 3. Numerical parity across 256 randomized pen drops matching Unitree drop protocol:
    //    z0 in [0.35, 0.65] encoded via 0.25 * tanh(4 * z), yaw in [-pi, pi], pitch in [-10deg, 10deg]
    let vm = NoesisVm::default();
    let mut state: u64 = 0x5EED_2026_1229;
    let mut next_u01 = || -> f64 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        ((state >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    };

    let mut exact_tick_matches = 0usize;
    let total_ticks = 256 * 48;

    for _ in 0..256 {
        let x = (next_u01() - 0.5) * 0.03;
        let y = (next_u01() - 0.5) * 0.03;
        let z = 0.35 + next_u01() * 0.30;
        let yaw = (next_u01() * 2.0 - 1.0) * std::f64::consts::PI;
        let pitch = (next_u01() * 2.0 - 1.0) * (10.0_f64.to_radians());

        let eye = [
            0.25 * (4.0 * x).tanh(),
            0.25 * (4.0 * y).tanh(),
            0.25 * (4.0 * z).tanh(),
            pitch.cos() * yaw.cos(),
            pitch.cos() * yaw.sin(),
            pitch.sin(),
        ];

        let expected = weng_python_reference_365b(&eye);
        let (actual_val, trace) = vm
            .eval_traced(&module, &eye)
            .expect("noesis evaluation must succeed");
        let actual = actual_val.as_seq().expect("output must be 48x22 Seq");
        assert_eq!(actual.len(), 48);
        assert!(trace.fuel_used <= trace.static_fuel_bound);

        // Every pose cycle must visit all 8 poses 6 times each (48 ticks total)
        assert_eq!(trace.cells[0].row_hits, vec![6, 6, 6, 6, 6, 6, 6, 6]);

        for (tick_exp, tick_act) in expected.iter().zip(actual.iter()) {
            assert_eq!(tick_act.len(), 22);
            let max_diff = tick_exp
                .iter()
                .zip(tick_act.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            if max_diff < 1e-12 {
                exact_tick_matches += 1;
            }
        }
    }

    // Because `atan2` vs `((x+1j*y)**1e-6).imag * 1e6` differs by < 7e-7 ticks,
    // >99.9% of all 12,288 simulated ticks match to machine epsilon (< 1e-12 rad)!
    assert!(
        exact_tick_matches >= total_ticks - 2,
        "expected >= {} exact tick matches out of {}, got {}",
        total_ticks - 2,
        total_ticks,
        exact_tick_matches
    );
}

#[test]
fn reflex_cache_hot_patch_preserves_control_topology_digest() {
    let base_src = fs::read_to_string("examples/dex_pen_spin.noe").unwrap();
    let thick_src = fs::read_to_string("examples/dex_pen_spin_thick.noe").unwrap();

    let mut base_mod = parse_noe(&base_src).unwrap();
    let thick_mod = parse_noe(&thick_src).unwrap();

    // Topology digest must be identical before and after 1.3s thick-pen weight adaptation
    assert_eq!(base_mod.topology_digest(), thick_mod.topology_digest());

    // Surgical hot-patch of ~0 transforms base_mod into thick_mod in-memory
    let new_weights = thick_mod.cell(0).unwrap().weights.clone();
    base_mod
        .patch_cell(0, new_weights, None, None)
        .expect("hot-patching ~0 must succeed");
    assert_eq!(base_mod, thick_mod);
}

#[test]
fn total_arithmetic_and_fuel_sandbox_never_panic_or_nan() {
    // Adversarial random-mutation program: division by zero, negative sqrt, huge exp, 0-mod
    let prog = "!N1 2\n= + / r0 0 Q -100\n= + E 99999 M r1 0\n@ + r2 r3";
    let module = parse_noe(prog).expect("adversarial program must parse");
    let vm = NoesisVm::default();
    let out = vm.eval(&module, &[42.0, -7.0]).expect("must not trap");
    let s = out.as_scalar().unwrap();
    assert!(
        s.is_finite(),
        "output must remain finite under total arithmetic"
    );

    // Hard fuel cap must deterministically abort before exceeding budget
    let low_fuel_vm = NoesisVm::with_fuel(3);
    let err = low_fuel_vm
        .eval(&module, &[1.0, 2.0])
        .expect_err("must hit fuel cap");
    assert!(err.to_string().contains("fuel limit exceeded"));
}

#[test]
fn reflex_classifier_and_nested_generators_work() {
    let cls_src = fs::read_to_string("examples/reflex_classifier.noe").unwrap();
    let cls_mod = parse_noe(&cls_src).unwrap();
    let vm = NoesisVm::default();
    let pred = vm.eval(&cls_mod, &[-0.8, 0.9, 0.2, 0.1]).unwrap();
    assert_eq!(pred, Value::Scalar(1.0));

    // Nested 2D generator `G 3 G 4 + * i0 10 i1`
    let nested = parse_noe("!N1 0\n@ G 3 G 4 + * i0 10 i1").unwrap();
    let grid = vm.eval(&nested, &[]).unwrap();
    assert_eq!(
        grid,
        Value::Seq(vec![
            vec![0.0, 1.0, 2.0, 3.0],
            vec![10.0, 11.0, 12.0, 13.0],
            vec![20.0, 21.0, 22.0, 23.0],
        ])
    );
}
