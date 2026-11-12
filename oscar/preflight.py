"""Fail before training if CUDA, Crafter, or the bundled Dreamer cannot run."""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'World_Model' / 'dreamerv3-main'))


def main():
    import jax
    import jax.numpy as jnp
    import crafter
    from dreamerv3.agent import Agent

    devices = jax.devices()
    print(f'Python: {sys.version}', flush=True)
    print(f'JAX: {jax.__version__}; devices: {devices}', flush=True)
    if not any(device.platform == 'gpu' for device in devices):
        raise RuntimeError('No JAX GPU detected. Run inside a GPU allocation.')
    value = jax.jit(lambda x: x @ x)(jnp.ones((32, 32)))
    value.block_until_ready()
    env = crafter.Env(size=(64, 64), seed=0)
    image = env.reset()
    assert image.shape == (64, 64, 3), image.shape
    for action in range(env.action_space.n):
        image, reward, done, info = env.step(action)
        if done:
            env.reset()
    print(f'Crafter: {crafter.__file__}; {env.action_space.n} actions')
    print(f'Dreamer: {Agent.__module__}; GPU execution and environment checks passed.')


if __name__ == '__main__':
    main()
