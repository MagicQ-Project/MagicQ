# Large-input mode for paired.py. Use the official HadaMAG serial API
# with one complete warmup and one timed call per independent input.
using HadaMAG
using LinearAlgebra
using Printf
using SHA

function measure_once(path, n)
    raw = read(path)
    d = 1 << n
    length(raw) == 2 * d * sizeof(ComplexF64) || error("unexpected fixture length")
    Base.ENDIAN_BOM == 0x04030201 || error("fixture must be little-endian")
    Threads.nthreads(:default) == 1 || error("one worker is required")
    BLAS.set_num_threads(1)
    psi = StateVec(copy(reinterpret(ComplexF64, raw)[1:d]))
    f() = SRE(psi, 2; backend=:serial, progress=false)
    expected, warm_loss = f()
    start = time_ns()
    value, loss = f()
    elapsed = (time_ns() - start) * 1e-9
    max(loss, warm_loss) < 1e-9 || error("large norm loss")
    isapprox(value, expected; atol=1e-12, rtol=2e-12) || error("inconsistent entropy")
    println("backend,representation,n,threads,repeat,batch,seconds,fourth,peak_rss_mib,lost_norm")
    @printf("hadamag_serial,pure,%d,1,1,1,%.17g,%.17g,%.9g,%.17g\n",
            n, elapsed, exp2(-value), Sys.maxrss()/2^20, loss)
    println(stderr, "HadaMAG ", pkgversion(HadaMAG), " / Julia ", VERSION,
            " / ", HadaMAG.fht_backend(), " / SHA256 ", bytes2hex(sha256(raw)))
end

measure_once(ARGS[1], parse(Int, ARGS[2]))
