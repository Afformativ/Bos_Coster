use backend::*;
use ark_ff::PrimeField;
use ark_ff::BigInteger;
use std::convert::TryInto;
use ark_ec::ProjectiveCurve; 
use ark_ec::group::Group;
use std::ops::Neg;
use num_bigint::BigUint;
use num_traits::{Zero, One, ToPrimitive};
use std::ops::{Shl, Shr, BitAnd};
use rand::{thread_rng, Rng};
use ark_bls12_381::{Fr, G1Affine};
use ark_ec::AffineCurve;  
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::path::Path;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::_rdtsc;

// Helper function to read CPU cycle counter
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn read_cycles() -> u64 {
    _rdtsc()
}

// ARM64 (Apple Silicon) cycle counter
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn read_cycles() -> u64 {
    let mut cycles: u64;
    std::arch::asm!("mrs {}, cntvct_el0", out(reg) cycles);
    cycles
}

// Fallback for other architectures
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
#[inline(always)]
unsafe fn read_cycles() -> u64 {
    panic!("CPU cycle counting only supported on x86_64 and aarch64")
}


#[derive(Clone)]
struct BCItem {
    n: BigUint,
    p: G1Affine,
}
// Max-heap by scalar only (point is ignored for ordering)
impl PartialEq for BCItem { fn eq(&self, o: &Self) -> bool { self.n == o.n } }
impl Eq for BCItem {}
impl PartialOrd for BCItem { fn partial_cmp(&self, o: &Self) -> Option<Ordering> { Some(self.n.cmp(&o.n)) } }
impl Ord for BCItem { fn cmp(&self, o: &Self) -> Ordering { self.n.cmp(&o.n) } }

fn pippenger_msm_be(
    scalars: &[BigUint],
    points: &[::ark_bls12_381::G1Affine], 
    window: usize,
    apply_halving: bool
) -> (::ark_bls12_381::G1Affine, usize, usize) {
    assert_eq!(scalars.len(), points.len(), "Scalars and points must have the same length");
    if scalars.is_empty() {
        return (G1Affine::zero(), 0, 0);
    }

    // operation counters
    let mut add_count = 0;
    let mut dbl_count = 0;

    let mut add_c = |acc: Option<G1Affine>, P: G1Affine| -> Option<G1Affine> {
        match acc {
            Some(A) => {
                add_count += 1;
                Some(add1!(A, P))
            }
            None => Some(P),
        }
    };
    let mut double_c = |acc: Option<G1Affine>| -> Option<G1Affine> {
        match acc {
            Some(A) => {
                dbl_count += 1;
                Some(sdbl1!(A))
            }
            None => None,
        }
    };

    // Apply halving technique if requested
    let (working_scalars, working_points): (Vec<BigUint>, Vec<G1Affine>) = if apply_halving {
        use ark_ff::FpParameters;
        use num_traits::{Zero, One};
        let modulus_bigint = <ark_bls12_381::FrParameters as FpParameters>::MODULUS;
        let r = BigUint::from_bytes_le(&modulus_bigint.to_bytes_le());
        
        let mut transformed_scalars = Vec::with_capacity(scalars.len());
        let mut transformed_points = Vec::with_capacity(points.len());
        
        for (ki, &pi) in scalars.iter().zip(points.iter()) {
            // Reduce ki modulo r first
            let ki_mod = ki % &r;
            if ki_mod.is_zero() {
                continue;
            }
            let is_even = (&ki_mod & BigUint::one()).is_zero();
            if is_even {
                transformed_scalars.push(&ki_mod >> 1);
                transformed_points.push(pi);
            } else {
                transformed_scalars.push((&r - &ki_mod) >> 1);
                transformed_points.push(pi.neg());
            }
        }
        (transformed_scalars, transformed_points)
    } else {
        (scalars.to_vec(), points.to_vec())
    };

    // 1) how many windows to cover all bits of a 256-bit scalar?
    let max_bits = working_scalars.iter()
        .map(|s: &BigUint| s.bits() as usize)
        .max()
        .unwrap_or(0);
    let num_windows = (max_bits + window - 1) / window;

    // 2) precompute mask = 2^window - 1
    let mask = (BigUint::one() << window) - BigUint::one();

    // 3) build an "unsigned‐windows" matrix
    let mut scalar_windows = Vec::with_capacity(working_scalars.len());
    for s in working_scalars.iter() {
        let mut row = Vec::with_capacity(num_windows);
        for j in 0..num_windows {
            let digit = s.clone()
                         .shr(j * window)
                         .bitand(&mask)
                         .to_usize()
                         .expect("window fits in usize");
            row.push(digit as u64);
        }
        scalar_windows.push(row);
    }

    // 4) Booth‐encode each row into signed digits
    let threshold = 1 << (window - 1);
    let base      = 1 << window;
    let booth_encoded: Vec<Vec<i64>> = scalar_windows
        .into_iter()
        .map(|row| {
            // rev[0] = highest window, rev[last] = lowest
            let rev: Vec<i64> = row.into_iter().rev().map(|x| x as i64).collect();
            let mut new_rev = vec![0; num_windows + 1];
            let mut carry = 0;
            for i in (0..num_windows).rev() {
                let v = rev[i] + carry;
                if v > threshold {
                    new_rev[i + 1] = v - base;
                    carry = 1;
                } else {
                    new_rev[i + 1] = v;
                    carry = 0;
                }
            }
            new_rev[0] = carry;
            new_rev
        })
        .collect();

    let new_num_windows = num_windows + 1;
    let bucket_size = threshold as usize + 1;

    // 5) per-window bucket accumulation over signed digits
    let mut g_values = vec![None; new_num_windows];
    for j in 0..new_num_windows {
        let mut buckets: Vec<Option<G1Affine>> = vec![None; bucket_size];
        for (digits, &pt) in booth_encoded.iter().zip(working_points.iter()) {
            let d = digits[j];
            if d > 0 {
                buckets[d as usize] = add_c(buckets[d as usize].take(), pt);
            } else if d < 0 {
                buckets[(-d) as usize] = add_c(buckets[(-d) as usize].take(), pt.neg());
            }
        }
        // drain buckets high→low
        let mut running: Option<G1Affine> = None;
        let mut acc: Option<G1Affine> = None;
        for k in (1..bucket_size).rev() {
            if let Some(bv) = buckets[k].take() {
                running = add_c(running, bv);
            }
            if let Some(rv) = running {
                acc = add_c(acc, rv);
            }
        }
        g_values[j] = acc;
    }

    // 6) combine windows, MSB first
    let mut q: Option<G1Affine> = None;
    for j in 0..new_num_windows {
        for _ in 0..window {
            q = double_c(q);
        }
        if let Some(gj) = g_values[j].take() {
            q = add_c(q, gj);
        }
    }
    let result = q.unwrap_or_else(|| G1Affine::zero());
    if apply_halving {
        println!("be halv : {:?} \n",sdbl1!(result));
        (sdbl1!(result), add_count, dbl_count + 1)
    } else {
        // println!("be reg : {:?} \n",result);
        (result, add_count, dbl_count)
    }
}
fn pippenger_msm(
    scalars: &[BigUint],
    points: &[::ark_bls12_381::G1Affine], 
    window: usize,
    apply_halving: bool
) -> (::ark_bls12_381::G1Affine, usize, usize) {
    assert_eq!(scalars.len(), points.len());
    if scalars.is_empty() {
        return (G1Affine::zero(), 0, 0);
    }

    let mut add_count = 0;
    let mut dbl_count = 0;

    let mut add_c = |acc: Option<G1Affine>, P: G1Affine| -> Option<G1Affine> {
        match acc {
            Some(A) => {
                add_count += 1;
                Some(add1!(A, P))
            }
            None => Some(P),
        }
    };
    let mut double_c = |acc: Option<G1Affine>| -> Option<G1Affine> {
        match acc {
            Some(A) => {
                dbl_count += 1;
                Some(sdbl1!(A))
            }
            None => None,
        }
    };

    // Apply halving technique if requested
    let (working_scalars, working_points): (Vec<BigUint>, Vec<G1Affine>) = if apply_halving {
        use ark_ff::FpParameters;
        use num_traits::{Zero, One};
        let modulus_bigint = <ark_bls12_381::FrParameters as FpParameters>::MODULUS;
        let r = BigUint::from_bytes_le(&modulus_bigint.to_bytes_le());
        
        let mut transformed_scalars = Vec::with_capacity(scalars.len());
        let mut transformed_points = Vec::with_capacity(points.len());
        
        for (ki, &pi) in scalars.iter().zip(points.iter()) {
            // Reduce ki modulo r first
            let ki_mod = ki % &r;
            if ki_mod.is_zero() {
                continue;
            }
            let is_even = (&ki_mod & BigUint::one()).is_zero();
            if is_even {
                transformed_scalars.push(&ki_mod >> 1);
                transformed_points.push(pi);
            } else {
                transformed_scalars.push((&r - &ki_mod) >> 1);
                transformed_points.push(pi.neg());
            }
        }
        (transformed_scalars, transformed_points)
    } else {
        (scalars.to_vec(), points.to_vec())
    };

    // 1) how many windows?
    let max_bits = working_scalars.iter().map(|s: &BigUint| s.bits() as usize).max().unwrap_or(0);
    let num_windows = (max_bits + window - 1) / window;

    // 2) per-window partial sums
    let mask = (BigUint::one() << window) - BigUint::one();
    let mut g_values = vec![None; num_windows];

    for j in 0..num_windows {
        // buckets 0..2^w-1
        let bucket_len = (mask.clone().to_usize().unwrap() + 1) as usize;
        let mut buckets = vec![None; bucket_len];

        // scatter
        for (s, P) in working_scalars.iter().zip(working_points.iter()) {
            let digit = ((s.shr(j * window)).bitand(&mask))
                .to_usize()
                .unwrap();
            if digit != 0 {
                buckets[digit] = add_c(buckets[digit].take(), P.clone());
            }
        }

        // drain buckets high→low
        let mut running: Option<G1Affine> = None;
        let mut acc: Option<G1Affine> = None;
        for d in (1..bucket_len).rev() {
            if let Some(B) = buckets[d].take() {
                running = add_c(running, B);
            }
            if let Some(R) = running.clone() {
                acc = add_c(acc, R);
            }
        }
        g_values[j] = acc;
    }

    // 3) combine windows
    let mut Q: Option<G1Affine> = None;
    for j in (0..num_windows).rev() {
        for _ in 0..window {
            Q = double_c(Q);
        }
        if let Some(Gj) = g_values[j].take() {
            Q = add_c(Q, Gj);
        }
    }
    
    // Double the result (halving technique requires final doubling)
    let result = Q.unwrap_or_else(|| G1Affine::zero());
    if apply_halving {
        println!("halv : {:?} \n",sdbl1!(result));
        (sdbl1!(result), add_count, dbl_count + 1)
    } else {
        // println!("reg : {:?} \n",result);
        (result, add_count, dbl_count)
    }
}
pub fn bos_coster_msm(
    scalars: &[BigUint],
    points:  &[G1Affine],
) -> (G1Affine, usize) {
    assert_eq!(scalars.len(), points.len(), "length mismatch");

    let mut add_count = 0;

    let mut heap = BinaryHeap::new();
    for (n, &p) in scalars.iter().zip(points.iter()) {
        if !n.is_zero() {
            heap.push(BCItem { n: n.clone(), p });
        }
    }
    if heap.is_empty() {
        return (G1Affine::zero(), 0);
    }
    if heap.len() == 1 {
        let t = heap.pop().unwrap();
        let fr = Fr::from_le_bytes_mod_order(&t.n.to_bytes_le());
        return (smul1!(fr, t.p), add_count);
    }

    while heap.len() > 1 {
        let a = heap.pop().unwrap();
        let b = heap.pop().unwrap();

        let n1 = a.n;
        let p1 = a.p;
        let n2 = b.n;
        let p2 = b.p;

        let sum = add1!(p2, p1);
        add_count += 1;

        let n1_minus_n2 = &n1 - &n2;

        if !n1_minus_n2.is_zero() {
            heap.push(BCItem { n: n1_minus_n2, p: p1 });
        }
        heap.push(BCItem { n: n2, p: sum });
    }

    let last = heap.pop().unwrap();
    let fr = Fr::from_le_bytes_mod_order(&last.n.to_bytes_le());
    //  println!("bos-COSTER: {:?}",smul1!(fr, last.p));
    (smul1!(fr, last.p), add_count)
}

fn pippenger_bos_coster(
    scalars: &[BigUint],
    points: &[G1Affine],
    window: usize,
) -> (G1Affine, usize, usize) {
    assert_eq!(scalars.len(), points.len(), "Scalars and points must have the same length");
    if scalars.is_empty() {
        return (G1Affine::zero(), 0, 0);
    }

    let mut add_count = 0;
    let mut dbl_count = 0;

    let mut add_c = |acc: Option<G1Affine>, P: G1Affine| -> Option<G1Affine> {
        match acc {
            Some(A) => {
                add_count += 1;
                Some(add1!(A, P))
            }
            None => Some(P),
        }
    };
    
    let mut double_c = |acc: Option<G1Affine>| -> Option<G1Affine> {
        match acc {
            Some(A) => {
                dbl_count += 1;
                Some(sdbl1!(A))
            }
            None => None,
        }
    };

    // Apply halving technique
    use ark_ff::FpParameters;
    let modulus_bigint = <ark_bls12_381::FrParameters as FpParameters>::MODULUS;
    let r = BigUint::from_bytes_le(&modulus_bigint.to_bytes_le());
    
    let mut working_scalars = Vec::with_capacity(scalars.len());
    let mut working_points = Vec::with_capacity(points.len());
    
    for (ki, &pi) in scalars.iter().zip(points.iter()) {
        let ki_mod = ki % &r;
        if ki_mod.is_zero() {
            continue;
        }
        let is_even = (&ki_mod & BigUint::one()).is_zero();
        if is_even {
            working_scalars.push(&ki_mod >> 1);
            working_points.push(pi);
        } else {
            working_scalars.push((&r - &ki_mod) >> 1);
            working_points.push(pi.neg());
        }
    }

    let max_bits = working_scalars.iter()
        .map(|s: &BigUint| s.bits() as usize)
        .max()
        .unwrap_or(0);
    let num_windows = (max_bits + window - 1) / window;
    let mask = (BigUint::one() << window) - BigUint::one();

    // Build scalar windows
    let mut scalar_windows = Vec::with_capacity(working_scalars.len());
    for s in working_scalars.iter() {
        let mut row = Vec::with_capacity(num_windows);
        for j in 0..num_windows {
            let digit = s.clone()
                         .shr(j * window)
                         .bitand(&mask)
                         .to_usize()
                         .expect("window fits in usize");
            row.push(digit as u64);
        }
        scalar_windows.push(row);
    }

    // Booth encode
    let threshold = 1 << (window - 1);
    let base      = 1 << window;
    let booth_encoded: Vec<Vec<i64>> = scalar_windows
        .into_iter()
        .map(|row| {
            let rev: Vec<i64> = row.into_iter().rev().map(|x| x as i64).collect();
            let mut new_rev = vec![0; num_windows + 1];
            let mut carry = 0;
            for i in (0..num_windows).rev() {
                let v = rev[i] + carry;
                if v > threshold {
                    new_rev[i + 1] = v - base;
                    carry = 1;
                } else {
                    new_rev[i + 1] = v;
                    carry = 0;
                }
            }
            new_rev[0] = carry;
            new_rev
        })
        .collect();

    let new_num_windows = num_windows + 1;

    // For each column, use Bos-Coster instead of bucketing
    let mut g_values = vec![None; new_num_windows];
    let mut bc_add_count = 0; // Track Bos-Coster additions separately
    
    for j in 0..new_num_windows {
        // Collect (scalar_digit, point) pairs for this column
        let mut column_scalars = Vec::new();
        let mut column_points = Vec::new();
        
        for (i, brow) in booth_encoded.iter().enumerate() {
            let w = brow[j];
            if w == 0 { continue; }
            
            let p_i = working_points[i];
            
            if w > 0 {
                column_scalars.push(BigUint::from(w as u64));
                column_points.push(p_i);
            } else {
                column_scalars.push(BigUint::from((-w) as u64));
                column_points.push(p_i.neg());
            }
        }
        
        // Use Bos-Coster for this column
        if !column_scalars.is_empty() {
            let (result, bc_adds) = bos_coster_msm(&column_scalars, &column_points);
            bc_add_count += bc_adds;
            g_values[j] = Some(result);
        }
    }

    // Apply Horner's rule (MSB first, double window times per iteration)
    let mut acc = None;
    for j in 0..new_num_windows {
        for _ in 0..window {
            acc = double_c(acc);
        }
        if let Some(gj) = g_values[j] {
            acc = add_c(acc, gj);
        }
    }

    // Add Bos-Coster additions to total
    add_count += bc_add_count;

    let result = acc.unwrap_or_else(|| G1Affine::zero());
    
    // Double the result (halving technique requires final doubling)
    println!("bos-COSTER pipengers: {:?}",sdbl1!(result));
    (sdbl1!(result), add_count, dbl_count + 1)
}

fn pippenger_crlc_bos_coster(
    scalars: &[BigUint],
    points:  &[::ark_bls12_381::G1Affine],
    window:  usize,
) -> (::ark_bls12_381::G1Affine, usize, usize) {
    use num_traits::{Zero, One};
    use std::ops::{Shr, BitAnd};
    use ::ark_bls12_381::G1Affine;

    assert_eq!(scalars.len(), points.len(), "Scalars and points must have the same length");
    if scalars.is_empty() {
        return (G1Affine::zero(), 0, 0);
    }

    // Helpers with counting
    let mut add_count = 0;
    let mut dbl_count = 0;

    let mut add_opt = |acc: Option<G1Affine>, p: G1Affine| -> Option<G1Affine> {
        match acc {
            Some(a) => {
                add_count += 1;
                Some(add1!(a, p))
            }
            None => Some(p),
        }
    };
    let mut dbl_opt = |acc: Option<G1Affine>| -> Option<G1Affine> {
        acc.map(|a| {
            dbl_count += 1;
            sdbl1!(a)
        })
    };

    // Apply halving technique
    use ark_ff::FpParameters;
    let modulus_bigint = <ark_bls12_381::FrParameters as FpParameters>::MODULUS;
    let r = BigUint::from_bytes_le(&modulus_bigint.to_bytes_le());
    
    let mut working_scalars = Vec::with_capacity(scalars.len());
    let mut working_points = Vec::with_capacity(points.len());
    
    for (ki, &pi) in scalars.iter().zip(points.iter()) {
        let ki_mod = ki % &r;
        if ki_mod.is_zero() {
            continue;
        }
        let is_even = (&ki_mod & BigUint::one()).is_zero();
        if is_even {
            working_scalars.push(&ki_mod >> 1);
            working_points.push(pi);
        } else {
            working_scalars.push((&r - &ki_mod) >> 1);
            working_points.push(pi.neg());
        }
    }

    // Window params over BigUint
    let max_bits    = working_scalars.iter().map(|s: &BigUint| s.bits() as usize).max().unwrap_or(0);
    let num_windows = (max_bits + window - 1) / window;
    let mask_big    = (BigUint::one() << window) - BigUint::one();

    // Unsigned window matrix (LSB-first per row)
    let mut scalar_windows = Vec::with_capacity(working_scalars.len());
    for s in working_scalars.iter() {
        let mut row = Vec::with_capacity(num_windows);
        for j in 0..num_windows {
            let digit = s.clone()
                .shr(j * window)
                .bitand(&mask_big)
                .to_usize()
                .expect("window fits in usize") as u64;
            row.push(digit);
        }
        scalar_windows.push(row);
    }

    // Booth encode to signed digits, length W = num_windows + 1 (adds carry slot)
    let threshold = 1 << (window - 1);
    let base      = 1 << window;
    let booth: Vec<Vec<i64>> = scalar_windows
        .into_iter()
        .map(|row| {
            let rev: Vec<i64> = row.into_iter().rev().map(|x| x as i64).collect();
            let mut out   = vec![0i64; num_windows + 1];
            let mut carry = 0i64;
            for i in (0..num_windows).rev() {
                let v = rev[i] + carry;
                if v > threshold {
                    out[i + 1] = v - base;
                    carry = 1;
                } else {
                    out[i + 1] = v;
                    carry = 0;
                }
            }
            out[0] = carry;
            out
        })
        .collect();

    // CRLC Clustering (continue over newly created rows as well)
    let mut proc_wins = booth.clone();
    let mut proc_pts  = working_points.to_vec();
    let W             = num_windows + 1;

    // Walk across all rows, including those appended during clustering.
    let mut i = 0usize;
    while i < proc_wins.len() {
        // scan windows MSB->LSB
        for j in (0..W).rev() {
            if proc_wins[i][j] == 0 { continue; }

            // bounded horizon to keep complexity in check
            let cap = (i + 6).min(proc_wins.len());

            let mut k = i + 1;
            while k < cap {
                if proc_wins[k][j] != proc_wins[i][j] { k += 1; continue; }

                // two-pointer over non-zeros ≤ j for rows i and k, stop after 2 matches
                let mut matches: Vec<usize> = Vec::with_capacity(2);
                let mut pi: isize = j as isize;
                let mut pk: isize = j as isize;

                let mut step_prev_nz = |row: &Vec<i64>, p: &mut isize| {
                    while *p >= 0 && row[*p as usize] == 0 { *p -= 1; }
                };

                while pi >= 0 && pk >= 0 && matches.len() < 2 {
                    step_prev_nz(&proc_wins[i], &mut pi);
                    step_prev_nz(&proc_wins[k], &mut pk);
                    if pi < 0 || pk < 0 { break; }

                    let ui = pi as usize;
                    let uk = pk as usize;

                    if ui == uk {
                        if proc_wins[i][ui] == proc_wins[k][uk] {
                            matches.push(ui);
                            if matches.len() >= 2 { break; }
                        }
                        pi -= 1; pk -= 1;
                    } else if ui > uk {
                        pi -= 1;
                    } else {
                        pk -= 1;
                    }
                }

                if matches.len() >= 2 {
                    // build cluster row with just the matched digits
                    let mut cluster = vec![0i64; W];
                    for &mj in &matches {
                        cluster[mj]       = proc_wins[i][mj];
                        proc_wins[i][mj] = 0;
                        proc_wins[k][mj] = 0;
                    }
                    // new point = Pi + Pk
                    let mut acc_pt: Option<G1Affine> = None;
                    acc_pt = add_opt(acc_pt, proc_pts[i]);
                    acc_pt = add_opt(acc_pt, proc_pts[k]);

                    proc_wins.push(cluster);
                    proc_pts.push(acc_pt.unwrap());
                    // keep scanning (i,j); advance k within horizon
                }

                k += 1;
            }
        }
        i += 1;
    }

    // Use Bos-Coster per column instead of bucketing
    let mut g_values: Vec<Option<G1Affine>> = vec![None; W];
    let mut bc_add_count = 0; // Track Bos-Coster additions separately
    
    for j in 0..W {
        // Collect (scalar_digit, point) pairs for this column
        let mut column_scalars = Vec::new();
        let mut column_points = Vec::new();
        
        for (row, &pt) in proc_wins.iter().zip(proc_pts.iter()) {
            let d = row[j];
            if d == 0 { continue; }
            
            if d > 0 {
                column_scalars.push(BigUint::from(d as u64));
                column_points.push(pt);
            } else {
                column_scalars.push(BigUint::from((-d) as u64));
                column_points.push(pt.neg());
            }
        }
        
        // Use Bos-Coster for this column
        if !column_scalars.is_empty() {
            let (result, bc_adds) = bos_coster_msm(&column_scalars, &column_points);
            bc_add_count += bc_adds;
            g_values[j] = Some(result);
        }
    }

    // Combine windows (MSB-first), doubling then adding
    let mut Q: Option<G1Affine> = None;
    for j in 0..W {
        for _ in 0..window { Q = dbl_opt(Q); }
        if let Some(gj) = g_values[j].take() { Q = add_opt(Q, gj); }
    }

    // Add Bos-Coster additions to total
    add_count += bc_add_count;

    let result = Q.unwrap_or_else(|| G1Affine::zero());
    
    // Double the result (halving technique requires final doubling)
    println!("CRLC+Bos-Coster: {:?}", sdbl1!(result));
    (sdbl1!(result), add_count, dbl_count + 1)
}

pub fn pippenger_window_size(npoints: usize) -> usize {
    let mut wbits = 0;
    let mut tmp = npoints;
    while tmp > 1 {
        tmp >>= 1;
        wbits += 1;
    }
    let result = if wbits > 12 {
        wbits - 3
    } else if wbits > 4 {
        wbits - 2
    } else if wbits > 0 {
        2
    } else {
        1
    };
    println!("window size: {}", result);
    result
}
fn main() {
    let G = genG1!();
    let n = 256;  // Number of scalars/points
    let samples = 1000;  // Number of iterations

    // Precompute points P₁…Pₙ once
    let mut points = Vec::with_capacity(n);
    let mut cur = G.clone();
    for _ in 0..n {
        points.push(cur.clone());
        cur = sdbl1!(cur);
    }

    let window = 56;
    // let window = pippenger_window_size(points.len());

    println!("Window size: {}", window);
    println!("Benchmark over {} samples (n={}):\n", samples, n);

    // Curve order (BLS12-381 scalar field modulus)
    use ark_ff::FpParameters;
    let modulus_bigint = <ark_bls12_381::FrParameters as FpParameters>::MODULUS;
    let curve_order = BigUint::from_bytes_le(&modulus_bigint.to_bytes_le());
    
    let mut rng = thread_rng();
    
    let mut tot_cycles_pippenger = 0u128;
    let mut tot_add_pippenger = 0u128;
    let mut tot_dbl_pippenger = 0u128;

    let mut tot_cycles_pippenger_be = 0u128;
    let mut tot_add_pippenger_be = 0u128;
    let mut tot_dbl_pippenger_be = 0u128;

    let mut tot_cycles_bos_coster = 0u128;
    let mut tot_add_bos_coster = 0u128;

    let mut tot_cycles_pippenger_bc = 0u128;
    let mut tot_add_pippenger_bc = 0u128;
    let mut tot_dbl_pippenger_bc = 0u128;

    let mut tot_cycles_crlc_bc = 0u128;
    let mut tot_add_crlc_bc = 0u128;
    let mut tot_dbl_crlc_bc = 0u128;

    for run in 0..samples {
        println!("Run #{}", run);
        
        // Generate random scalars for this iteration
        let big_scalars: Vec<BigUint> = (0..n)
            .map(|_| {
                loop {
                    let mut buf = [0u8; 32];
                    rng.fill(&mut buf);
                    let s = BigUint::from_bytes_le(&buf);
                    if s < curve_order {
                        break s;
                    }
                }
            })
            .collect();

        // // Regular Pippenger
        // let start_cycles = unsafe { read_cycles() };
        // let (_res_pippenger, adds_pippenger, dbls_pippenger) = pippenger_msm(&big_scalars, &points, window, true);
        // let end_cycles = unsafe { read_cycles() };
        // tot_cycles_pippenger += (end_cycles - start_cycles) as u128;
        // tot_add_pippenger += adds_pippenger as u128;
        // tot_dbl_pippenger += dbls_pippenger as u128;

        // // Pippenger with Booth encoding
        // let start_cycles = unsafe { read_cycles() };
        // let (_res_pippenger_be, adds_pippenger_be, dbls_pippenger_be) = pippenger_msm_be(&big_scalars, &points, window, true);
        // let end_cycles = unsafe { read_cycles() };
        // tot_cycles_pippenger_be += (end_cycles - start_cycles) as u128;
        // tot_add_pippenger_be += adds_pippenger_be as u128;
        // tot_dbl_pippenger_be += dbls_pippenger_be as u128;

        // Bos-Coster
        // let start_cycles = unsafe { read_cycles() };
        // let (_res_bos_coster, adds_bos_coster) = bos_coster_msm(&big_scalars, &points);
        // let end_cycles = unsafe { read_cycles() };
        // tot_cycles_bos_coster += (end_cycles - start_cycles) as u128;
        // tot_add_bos_coster += adds_bos_coster as u128;

        // Pippenger-BosCoste r (Pippenger-style with Bos-Coster per column)
        let start_cycles = unsafe { read_cycles() };
        let (_res_pippenger_bc, adds_pippenger_bc, dbls_pippenger_bc) = pippenger_bos_coster(&big_scalars, &points, window);
        let end_cycles = unsafe { read_cycles() };
        tot_cycles_pippenger_bc += (end_cycles - start_cycles) as u128;
        tot_add_pippenger_bc += adds_pippenger_bc as u128;
        tot_dbl_pippenger_bc += dbls_pippenger_bc as u128;

        // CRLC + Bos-Coster
        let start_cycles = unsafe { read_cycles() };
        let (_res_crlc_bc, adds_crlc_bc, dbls_crlc_bc) = pippenger_crlc_bos_coster(&big_scalars, &points, window);
        let end_cycles = unsafe { read_cycles() };
        tot_cycles_crlc_bc += (end_cycles - start_cycles) as u128;
        tot_add_crlc_bc += adds_crlc_bc as u128;
        tot_dbl_crlc_bc += dbls_crlc_bc as u128;
    }

    // Compute averages
    let avg_cycles_pippenger = tot_cycles_pippenger / samples as u128;
    let avg_add_pippenger = tot_add_pippenger as f64 / samples as f64;
    let avg_dbl_pippenger = tot_dbl_pippenger as f64 / samples as f64;

    let avg_cycles_pippenger_be = tot_cycles_pippenger_be / samples as u128;
    let avg_add_pippenger_be = tot_add_pippenger_be as f64 / samples as f64;
    let avg_dbl_pippenger_be = tot_dbl_pippenger_be as f64 / samples as f64;

    let avg_cycles_bos_coster = tot_cycles_bos_coster / samples as u128;
    let avg_add_bos_coster = tot_add_bos_coster as f64 / samples as f64;

    let avg_cycles_pippenger_bc = tot_cycles_pippenger_bc / samples as u128;
    let avg_add_pippenger_bc = tot_add_pippenger_bc as f64 / samples as f64;
    let avg_dbl_pippenger_bc = tot_dbl_pippenger_bc as f64 / samples as f64;

    let avg_cycles_crlc_bc = tot_cycles_crlc_bc / samples as u128;
    let avg_add_crlc_bc = tot_add_crlc_bc as f64 / samples as f64;
    let avg_dbl_crlc_bc = tot_dbl_crlc_bc as f64 / samples as f64;

    println!("\n========== RESULTS ==========\n");

    // println!("Regular Pippenger:");
    // println!("  avg cycles   = {:.0}", avg_cycles_pippenger as f64);
    // println!("  avg adds     = {:.2}", avg_add_pippenger);
    // println!("  avg doublings= {:.2}", avg_dbl_pippenger);

    // println!("\nPippenger with Booth Encoding (with halving):");
    // println!("  avg cycles   = {:.0}", avg_cycles_pippenger_be as f64);
    // println!("  avg adds     = {:.2}", avg_add_pippenger_be);
    // println!("  avg doublings= {:.2}", avg_dbl_pippenger_be);

    // println!("\nBos-Coster:");
    // println!("  avg cycles   = {:.0}", avg_cycles_bos_coster as f64);
    // println!("  avg adds     = {:.2}", avg_add_bos_coster);

    println!("\nPippenger-BosCoste r (Booth encoding + Bos-Coster per column + Horner + halving):");
    println!("  avg cycles   = {:.0}", avg_cycles_pippenger_bc as f64);
    println!("  avg adds     = {:.2}", avg_add_pippenger_bc);
    println!("  avg doublings= {:.2}", avg_dbl_pippenger_bc);

    println!("\nCRLC + Bos-Coster (CRLC clustering + Bos-Coster per column + halving):");
    println!("  avg cycles   = {:.0}", avg_cycles_crlc_bc as f64);
    println!("  avg adds     = {:.2}", avg_add_crlc_bc);
    println!("  avg doublings= {:.2}", avg_dbl_crlc_bc);
   
}
