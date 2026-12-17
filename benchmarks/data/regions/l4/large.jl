using HadaMAG, CUDA, Statistics
println("HADAVERSIONS ",VERSION," ",pkgversion(HadaMAG)," ",pkgversion(CUDA))
function timed(a,b,t)
    CUDA.synchronize()
    t0=time_ns()
    r,lost=SRE(a,2;backend=:cuda,progress=false,batch=b,threads=t)
    CUDA.synchronize()
    @assert abs(lost)<1e-8
    return (time_ns()-t0)*1e-9,r
end
timed(StateVec(copy(reinterpret(ComplexF64,read("v-16-0.bin")))),1024,256)
open("stress-hada.csv","w") do f
 println(f,"n,seed,repeat,seconds,sre2,batch,threads")
 for n in [19,20]
    a = StateVec(copy(reinterpret(ComplexF64, read("v-$n-0.bin"))))
    dt, r = timed(a, 1024, 256)
    println(f, join((n, 0, 1, dt, r, 1024, 256), ","))
    flush(f)
 end
end
