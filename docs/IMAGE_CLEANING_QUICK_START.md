# Image Cleaning Module - Quick Guide

## ✅ Implementation Complete!

Module untuk membersihkan border lines, noise, dan artifacts dari gambar telah diimplementasikan.

## 🎯 Features

1. **Border Line Removal** - Hapus garis tepi dari scanner/frame
2. **Thin Line Removal** - Hapus garis tipis (noise)
3. **Edge Component Removal** - Hapus noise di tepi gambar
4. **Aspect Ratio Filtering** - Hapus komponen terlalu panjang/tipis
5. **Advanced Noise Removal** - Pembersihan noise umum

## 📁 Files

- `src/utils/cleaning.py` - New cleaning module (308 lines)
- `src/02_preprocessing.py` - Updated with cleaning integration
- `config/config.yaml` - New cleaning section added

## 🚀 Usage

```bash
# Run preprocessing dengan cleaning enabled
python src/02_preprocessing.py
```

Output baru: `output/preprocessing_*/train/3.5_cleaned/`

## ⚙️ Configuration

Edit `config/config.yaml`:

```yaml
cleaning:
  enable: true  # Toggle on/off
  border_margin: 15  # Border detection margin
  max_line_thickness: 3  # Remove lines ≤3px thick
  min_component_area: 50  # Remove components <50px²
  max_aspect_ratio: 10  # Remove very thin/long objects
```

## 📊 Benefits

- ✅ Cleaner training data
- ✅ Better feature extraction
- ✅ Improved model accuracy
- ✅ Robust to scanner artifacts

## 🔧 Tuning

**Too aggressive?** (Aksara parts removed)
```yaml
min_component_area: 30  # Reduce
max_line_thickness: 2
```

**Not enough?** (Noise still present)
```yaml
border_margin: 20  # Increase
min_component_area: 100
```

---
**Ready to use!** Run preprocessing and check `3.5_cleaned` output folder.
