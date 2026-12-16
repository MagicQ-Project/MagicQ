# HadaMAG public CUDA API on exactly the same complex128 fixture as gpu_sre.py.
using HadaMAG, CUDA, Statistics
function trial(n)
    a = StateVec(copy(reinterpret(ComplexF64,read("vector$n.bin"))))
    function run(batch,threads)
        CUDA.synchronize()
        start = time_ns()
        value, lost = SRE(a, 2; backend=:cuda, progress=false, batch=batch, threads=threads)
        CUDA.synchronize()
        elapsed = (time_ns()-start)*1e-6
        @assert lost < 1e-8
        return elapsed, value
    end
    options = [(128,128), (128,256), (512,256), (1024,256)]
    if n == 18
        # Fixed launch parameters from the 16-qubit run, no tuning here.
        b,t = (1024,256)
        first, expected = run(b,t)
        times = Float64[]
        count = 3
    else
        first, expected = run(128,128)
        # Separate tuning from reported trials.
        times = [median([run(b,t)[1] for _ in 1:3]) for (b,t) in options]
        b,t = options[argmin(times)]
        count = 10
    end
    samples = [run(b,t) for _ in 1:count]
    @assert all(abs(v-expected)<1e-10 for (_,v) in samples)
    println("HADA ", n," ",expected," ",b," ",t," ",first," ",times," ",[ms for (ms,_) in samples])
    flush(stdout)
end
println("VERSIONS ",VERSION," ",pkgversion(HadaMAG)," ",pkgversion(CUDA))
for n in (isempty(ARGS) ? [10,12,14,16] : parse.(Int, ARGS))
    trial(n)
end
