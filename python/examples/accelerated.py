"""Run with python accelerated.py or python accelerated.py --cuda."""
import argparse
import numpy as np
import magicq as mq


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true", help="require a working NVIDIA CUDA device")
    args = parser.parse_args()
    device = "cuda" if args.cuda else "cpu"
    psi = mq.State.plus(1)
    mq.Circuit(1).t(0).apply(psi)
    scan = mq.noise_scan(psi, np.linspace(0, 1, 101), device=device)
    rho = mq.Density.pure(psi)
    rho.depolarize(0, 0.2)
    print(f"{scan.backend}: W2={scan.witness2[20]:.6f}, robustness={mq.robustness(rho):.6f}")
    np.testing.assert_allclose(scan.witness2[20], mq.moments(rho).witness2, atol=1e-11)
    if args.cuda:
        import cupy as cp
        from magicq import gpu
        from magicq.gpu_evolution import noisy_layers

        start = mq.State.zero(2).amplitudes()
        layers = [mq.Circuit(2).h(0).t(0), mq.Circuit(2).cnot(0, 1)]
        states = noisy_layers(cp.asarray(start), layers, [0.0, 0.05, 0.2, 1.0])
        values = gpu.moments(states, kind="density").witness2.get()
        print("With noise after each layer:", values)
        np.testing.assert_allclose(values[[0, -1]], [np.log2(4/3), -4.0], atol=1e-11)


if __name__ == "__main__":
    main()
