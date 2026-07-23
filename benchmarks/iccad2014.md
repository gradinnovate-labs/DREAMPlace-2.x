# ICCAD 2014 Benchmarks (iccad2014)

ICCAD 2014 CAD Contest — Problem 2: *Incremental Timing-Driven Placement*.

These circuits are **not** redistributed here and have no public auto-download
tarball. Please obtain them from the official contest source and place each
design under `benchmarks/iccad2014/<design>/`.

## Circuits expected by DREAMPlace configs (`test/iccad2014/lefdef/*.json`)

| design          | tech. LEF        | DEF                | verilog        |
|-----------------|------------------|--------------------|----------------|
| b19             | techlib.lef      | b19.def            | b19.v          |
| leon2           | techlib.lef      | leon2.def          | leon2.v        |
| leon3mp         | techlib.lef      | leon3mp.def        | leon3mp.v      |
| mgc_edit_dist   | techlib.lef      | mgc_edit_dist.def  | mgc_edit_dist.v|
| mgc_matrix_mult | techlib.lef      | mgc_matrix_mult.def| mgc_matrix_mult.v|
| netcard         | techlib.lef      | netcard.def        | netcard.v      |
| vga_lcd         | techlib.lef      | vga_lcd.def        | vga_lcd.v      |

Target layout after extraction:

```
benchmarks/iccad2014/
├── b19/
│   ├── techlib.lef
│   ├── b19.def
│   └── b19.v
├── leon2/
│   └── ...
└── ...
```

## How to obtain

Official contest page (ICCAD 2014 CAD Contest):
  http://iccad-contests.org/

Once you have an archive (e.g. `iccad2014.tar.xz`) whose root contains an
`iccad2014/` directory, inject it with:

```bash
python benchmarks/download_benchmarks.py \
    --suite iccad2014 \
    --local-archive iccad2014=/path/to/iccad2014.tar.xz
```

If your archive has a different internal layout, extract it manually so that
the `benchmarks/iccad2014/<design>/` structure above is produced, then verify:

```bash
python benchmarks/download_benchmarks.py --list
```
