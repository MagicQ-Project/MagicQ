# External CPU comparison using the normal HadaMAG.jl API of Sierant,
# Vallès-Muns and Garcia-Saez, doi:10.22331/q-2026-04-10-2059.
using HadaMAG
using LinearAlgebra
using Printf
using SHA

function measure(path, n, repeats)
    d = 2^n
    bytes = read(path)
    length(bytes) == 2 * d * sizeof(ComplexF64) || error("expected two complex128 vectors")
    Base.ENDIAN_BOM == 0x04030201 || error("the input fixture is little-endian")
    state = StateVec(copy(reinterpret(ComplexF64, bytes)[1:d]))
    workers = Threads.nthreads(:default)
    backend = workers == 1 ? :serial : :threads
    BLAS.set_num_threads(1)
    evaluate() = SRE(state, 2; backend=backend, progress=false)
    expected, lost = evaluate() # compile and warm the complete public call
    lost < 1e-9 || error("unexpected lost norm in the warm-up")
    start = time_ns()
    evaluate()
    warm = (time_ns() - start) / 1e9
    batch = clamp(trunc(Int, .01 / max(warm, 1e-9)), 1, 256)
    println("backend,representation,n,threads,repeat,batch,seconds,fourth,peak_rss_mib,lost_norm")
    for r in 1:repeats
        total, worst_lost = 0., 0.
        start = time_ns()
        for _ in 1:batch
            bits, loss = evaluate()
            total += bits
            worst_lost = max(worst_lost, loss)
        end
        elapsed = (time_ns() - start) * 1e-9 / batch
        value = total / batch
        isapprox(value, expected; atol=1e-12, rtol=2e-12) || error("inconsistent entropy")
        worst_lost < 1e-9 || error("lost norm exceeded numeric tolerance")
        @printf("hadamag_%s,pure,%d,%d,%d,%d,%.17g,%.17g,%.9g,%.17g\n",
                backend, n, workers, r, batch, elapsed, exp2(-value), Sys.maxrss()/2^20, worst_lost)
    end
    println(stderr, "HadaMAG ", pkgversion(HadaMAG), " / Julia ", VERSION, " / ", HadaMAG.fht_backend(),
            " / SHA256 ", bytes2hex(sha256(bytes)))
end

length(ARGS) == 3 || error("usage: hadamag.jl fixture.bin n repeats")
measure(ARGS[1], parse(Int, ARGS[2]), parse(Int, ARGS[3]))
