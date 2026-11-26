# gfx938 Prebuilt Binaries

Prebuilt binaries for Hygon DCU gfx938 can be placed here.
To build from source:

```bash
cd ../../csrc
HIP_ARCH=gfx938 python setup.py build_ext --inplace
cp _dcu_rms_rope*.so ../prebuilt/gfx938/
```
