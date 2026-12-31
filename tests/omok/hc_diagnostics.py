"""CPU readback for the OMOK mHC replay. No dependency on the NPU extension."""
import math

import torch


MIXES = ("new_prev_mix", "new_post_mix", "new_comb_res_mix")


def native_pairs(a, b, native, extra_layers=()):
    """Yield the last two native outputs at each requested depth, always including two."""
    extra_layers = tuple(extra_layers)
    if any(type(n) is not int or n not in (4, 8) for n in extra_layers):
        raise ValueError("extra HC depths must be 4 or 8")
    depths = {2, *extra_layers}
    right = native(a)
    for i in range(1, max(depths)):
        left = right
        inputs = dict(b if i % 2 else a)
        inputs.update(x=left["y_bf16"], residual=left["new_residual"],
                      post_mix=left["new_post_mix"], comb_res_mix=left["new_comb_res_mix"],
                      shifted_prev_mix=left["new_prev_mix"])
        right = native(inputs)
        if i + 1 in depths:
            yield i + 1, left, right


def snapshot(fields):
    # The next launch overwrites scratch. Keep host snapshots even for CPU mocks.
    return {k: v.detach().to(device="cpu", copy=True) for k, v in fields.items() if v is not None}


def read_scratch(scratch, rows):
    """Decode live GM fields only. The rest of a 64-row allocation can legitimately be NaN."""
    pitch = (rows + 63) // 64 * 64
    if scratch.dtype != torch.uint8 or scratch.numel() != pitch * 1024 or not scratch.is_contiguous():
        raise ValueError("unexpected HC scratch layout")
    data = scratch.detach().to(device="cpu", copy=True).view(torch.float32).flatten()
    out = {}
    for bank, base in (("previous", 24*pitch), ("current", 0)):
        for key, offset, width in zip(MIXES, (0, 4, 8), (4, 4, 16)):
            start = base + offset*pitch
            out[f"{bank}.{key}"] = data[start:start + rows*width].view(rows, 4, width//4)

    # MegaHCWorkspaceLayout reserves 8 K splits. The HC statistics follow
    # prenorm in 64-row groups. RMS uses max(epilogue M, sub-block M) = 16.
    start = 48*pitch
    for name, block, cols in (("prenorm", 64, 24), ("hc_sqr_sum", 64, 1), ("rms_sqr_sum", 16, 1)):
        end = start + pitch*8*cols
        v = data[start:end].view(-1, 8, block, cols).transpose(1, 2)
        out[name] = v.reshape(pitch, 8, cols)[:rows]
        start = end
    return out


def expected_fields(left, right, fused):
    fields = {f"current.{k}": right[k] for k in MIXES}
    fields["previous.new_prev_mix"] = left["new_prev_mix"]
    if fused:
        fields["previous.new_post_mix"] = left["new_post_mix"]
        fields["previous.new_comb_res_mix"] = left["new_comb_res_mix"]
    else:
        fields["previous.new_post_mix"] = torch.zeros_like(left["new_post_mix"])
        fields["previous.new_comb_res_mix"] = torch.eye(4, device="cpu").expand_as(left["new_comb_res_mix"])
    return fields


def final_outputs(right):
    """FP32 post and final merge from native right-sublayer outputs on their own device."""
    trunk = torch.einsum("tij,tih->tjh", right["new_comb_res_mix"], right["new_residual"].float())
    trunk = (trunk + right["new_post_mix"] * right["y_bf16"].float().unsqueeze(1)).bfloat16()
    merged = (trunk.float() * right["new_prev_mix"]).sum(1).bfloat16()
    return {"residual": trunk, "x": merged}


def coordinates(flat, shape):
    indices = []
    for extent in reversed(shape):
        flat, i = divmod(flat, extent)
        indices.append(i)
    return tuple(reversed(indices))


def describe(value):
    # Include the raw representation for poison fills and device NaN payloads.
    bits = int.from_bytes(bytes(value.reshape(1).view(torch.uint8)), "little")
    return f"{value.item()} bits={bits:#x}"


def nonfinite(label, value):
    bad = ~torch.isfinite(value)
    count = int(bad.sum())
    if not count:
        return None
    # Do not materialize one coordinate tuple for every invalid element.
    index = coordinates(int(bad.flatten().to(torch.uint8).argmax()), value.shape)
    return f"{label} nonfinite={count}/{value.numel()} first={index} value={describe(value[index])}"


def relative_l2(got, expected):
    """Compute on CPU in FP64 so finite BF16 inputs cannot overflow the norm."""
    if got.shape != expected.shape:
        raise ValueError("HC comparison shape mismatch")
    ref = expected.double()
    num = (got.double() - ref).norm().item()
    den = ref.norm().item()
    if not math.isfinite(num) or not math.isfinite(den):
        raise ValueError(f"HC nonfinite norm numerator={num} denominator={den}")
    # The non-fused post bank is exactly zero.
    return num / den if den else (0. if not num else math.inf)


def compare(label, actual, expected, *, verbose=False):
    """Check every field even after a failure. Keep the original strict 1% final bound."""
    failures = []
    metrics = []
    for key, value in actual.items():
        name = f"{label}.{key}"
        problem = nonfinite(name, value)
        if problem:
            failures.append(problem)
            continue
        if key not in expected:
            continue
        ref = expected[key]
        if not torch.isfinite(ref).all():
            # The reference is checked separately. Never form a ratio against invalid data.
            failures.append(f"{name} invalid reference")
            continue
        error = relative_l2(value, ref)
        metrics.append(f"{key}={error:.6g}")
        if not error < 0.01:
            # A finite outlier in a normalized row may overflow only in the next sublayer.
            worst = coordinates(int((value.double() - ref.double()).abs().argmax()), value.shape)
            failures.append(f"{name} rel_l2={error:.6g} worst={worst} "
                            f"got={describe(value[worst])} expected={describe(ref[worst])}")
    if verbose or failures:
        print(f"{label} rel_l2 " + " ".join(metrics), flush=True)
    return failures


def run_cases(launch, seed, scratch_size, left, right, reference, *, diagnostic=False, layers=2):
    """Exercise both transitions and a warm replay with the same scratch pointer."""
    rows = seed.shape[0]
    prefix = f"HC rows={rows} layers={layers}"
    failures = []
    native = [("left", snapshot(left)), ("right", snapshot(right)), ("final", snapshot(reference))]
    for stage, outputs in native:
        for key, value in outputs.items():
            problem = nonfinite(f"{prefix}.reference.{stage}.{key}", value)
            if problem:
                failures.append(problem)
    left_host, right_host, final = [outputs for _, outputs in native]
    if diagnostic or failures:
        failures += compare(prefix + ".reference.device_post", final, final_outputs(right_host), verbose=True)

    # Preserve the actual NPU pointer for zero/poison and warm runs. Values outside
    # the active workspace are canaries, not extra storage available to the kernel.
    guard = 512
    arena = torch.full((scratch_size+2*guard,), 0x5a, device=seed.device, dtype=torch.uint8)
    scratch = arena[guard:-guard]
    for fused in (True, False):
        expected = {**expected_fields(left_host, right_host, fused), **final}
        baseline = None
        for fill in ("ff", "00", "reuse"):
            if fill != "ff" and not (diagnostic or failures):
                break
            label = f"{prefix} fused={fused} scratch={fill}"
            if fill != "reuse":
                scratch.fill_(int(fill, 16))
            x = seed.clone()
            residual = torch.full_like(reference["residual"], float("nan"))
            launch(residual, x, scratch, fused)
            fields = read_scratch(scratch, rows)
            fields.update(snapshot({"residual": residual, "x": x}))
            for side, canary in (("before", arena[:guard]), ("after", arena[-guard:])):
                if not (canary.cpu() == 0x5a).all():
                    raise AssertionError(f"{label} overwrote {side} scratch")
            failures += compare(label, fields, expected, verbose=diagnostic or bool(failures))
            if baseline is None:
                baseline = fields
            else:
                # Differences are evidence, not proof of an uninitialised read.
                changed = [k for k, v in fields.items()
                           if not torch.equal(v.contiguous().view(torch.uint8),
                                              baseline[k].contiguous().view(torch.uint8))]
                print(f"{label} changed_vs_ff={','.join(changed) or 'none'}", flush=True)
    if failures:
        raise AssertionError("\n".join(failures))
