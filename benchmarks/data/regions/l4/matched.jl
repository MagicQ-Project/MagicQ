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
open("gpu-hadamag.csv","w") do f
 println(f,"n,seed,repeat,seconds,sre2,batch,threads")
 for n in [8,10,12,14,16,17,18]
    opts=[(128,128),(128,256),(512,256),(1024,256)]
    b,t=1024,256
    if n<=16
      v=fill(complex(1.0/sqrt(2^n),0.),2^n); at=StateVec(v)
      timed(at,128,128)
      times=[median([timed(at,B,T)[1] for _ in 1:2]) for (B,T) in opts]
      b,t=opts[argmin(times)]
    end
    for seed in 0:4
       a=StateVec(copy(reinterpret(ComplexF64,read("v-$n-$seed.bin"))))
       for i in 0:(n<=16 ? 3 : 1)
           dt,r=timed(a,b,t)
           println(f,join((n,seed,i,dt,r,b,t),","));flush(f)
       end
    end
    println("HADA ",n," ",b," ",t);flush(stdout)
 end
end
