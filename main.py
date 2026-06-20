#AMDG
from astropy.io import fits
import pandas as pd
import os
import numpy as np
import math
import matplotlib.pyplot as plt
from scipy.interpolate import UnivariateSpline

files_argon_bias=['20221024_BIAS.1.fits', '20221024_BIAS.2.fits', '20221024_BIAS.3.fits', '20221024_BIAS.4.fits', '20221024_BIAS.5.fits', '20221024_BIAS.6.fits', '20221024_BIAS.7.fits', '20221024_BIAS.8.fits', '20221024_BIAS.9.fits', '20221024_BIAS.fits']
stack=np.array([fits.getdata(f) for f in files_argon_bias])
median_frame=np.median(stack, axis=0)
header=fits.getheader(files_argon_bias[0])
fits.writeto('master_bias_argon.fits', median_frame, header, overwrite=True)
master_bias_argon=fits.getdata('master_bias_argon.fits', ext=0)
 
files_neon_bias=['BIAS.1.fits', 'BIAS.2.fits', 'BIAS.fits']
stack=np.array([fits.getdata(f) for f in files_neon_bias])
median_frame=np.median(stack, axis=0)
header=fits.getheader(files_neon_bias[0])
fits.writeto('master_bias_neon.fits', median_frame, header, overwrite=True)
master_bias_neon=fits.getdata('master_bias_neon.fits', ext=0)
 
fits_files_argon=['20221024_calib_Ar_0004s.4.fits', '20221024_calib_Ar_0004s.7.fits', '20221024_calib_Ar_0004s.9.fits', '20221013_Altair_60s.fits', '20221013_Jupiter_5s.1.fits', '20221013_Jupiter_5s.2.fits', '20221013_Jupiter_5s.3.fits', '20221013_Jupiter_5s.fits', '20221013_M27_300s.fits', '20221013_M31_300s.fits', '20221013_M57_60s.fits', '20221013_M57_300s.fits', '20221013_Saturn_30s.1.fits', '20221013_Saturn_30s.fits', '20221013_Vega_3s.1.fits', '20221013_Vega_3s.2.fits', '20221013_Vega_3s.3.fits', '20221013_Vega_3s.fits', '20221013_Vega10s.fits']
for f in fits_files_argon:
    with fits.open(f) as hdul:
        data=hdul[0].data
        header=hdul[0].header
        corrected=data-master_bias_argon
        base, ext=os.path.splitext(f)
        output_name=base+'_corrected'+ext
        fits.writeto(output_name, corrected, header, overwrite=True)
        print(f"Saved: {output_name}")
 
fits_files_neon=['ContinuumLamp.1.fits', 'ContinuumLamp.2.fits', 'ContinuumLamp.fits', 'NeonLamp.1.fits', 'NeonLamp.2.fits', 'NeonLamp.fits']
for f in fits_files_neon:
    with fits.open(f) as hdul:
        data=hdul[0].data
        header=hdul[0].header
        corrected=data-master_bias_neon
        base, ext=os.path.splitext(f)
        output_name=base+'_corrected'+ext
        fits.writeto(output_name, corrected, header, overwrite=True)
        print(f"Saved: {output_name}")
 
with fits.open("20221013_Altair_60s_corrected.fits") as hdul:
    data=hdul[0].data
stripe=data[:, 2641:2646]
row_means=np.mean(stripe, axis=1)
plt.figure(figsize=(10, 5))
plt.plot(np.arange(len(row_means)), row_means)
plt.xlabel("Y position")
plt.ylabel("Max pixel value")
plt.title("Average pixel value along Y axis")
plt.grid(True)
plt.savefig("Altair_60s_spectrum.png", dpi=150, bbox_inches="tight")
plt.close()
with fits.open("NeonLamp_corrected.fits") as hdul:
    data=hdul[0].data
stripe=data[:, 2641:2646]
row_means=np.mean(stripe, axis=1)
plt.figure(figsize=(10, 5))
plt.plot(np.arange(len(row_means)), row_means)
plt.xlabel("Y position")
plt.ylabel("Max pixel value")
plt.title("Average pixel value along Y axis")
plt.grid(True)
plt.savefig("NeonLamp_Altair_spectrum.png", dpi=150, bbox_inches="tight")
plt.show()
plt.close()
with fits.open("20221013_Vega10s_corrected.fits") as hdul:
    data=hdul[0].data
stripe=data[:, 2659:2667]
row_means=np.max(stripe, axis=1)
plt.figure(figsize=(10, 5))
plt.plot(np.arange(len(row_means)), row_means)
plt.xlabel("Y position")
plt.ylabel("Max pixel value")
plt.title("Average pixel value along Y axis")
plt.grid(True)
plt.savefig("Vega_10s_spectrum.png", dpi=150, bbox_inches="tight")
plt.close()
with fits.open("NeonLamp_corrected.fits") as hdul:
    data=hdul[0].data
stripe=data[:, 2659:2667]
row_means=np.mean(stripe, axis=1)
plt.figure(figsize=(10, 5))
plt.plot(np.arange(len(row_means)), row_means)
plt.xlabel("Y position")
plt.ylabel("Max pixel value")
plt.title("Average pixel value along Y axis")
plt.grid(True)
plt.savefig("NeonLamp_Vega_spectrum.png", dpi=150, bbox_inches="tight")
plt.show()
plt.close()
 
lambda_altair=[703.241, 724.517, 640.225, 692.947, 743.89, 837.761, 849.536, 650.653, 667.824, 614.306]
pixels_altair=[2084, 2318, 1582, 2002, 2473, 3228, 3323, 1665, 1802, 1376]
A = np.vstack([pixels_altair, np.ones(len(pixels_altair))]).T
m, c = np.linalg.lstsq(A, lambda_altair, rcond=None)[0]
y=[]
for i in pixels_altair:
    y.append(m*i+c)
plt.scatter(pixels_altair, lambda_altair)
plt.plot(pixels_altair, y)
plt.xlabel("Y position")
plt.ylabel("Max pixel value")
plt.title("Average pixel value along Y axis with linear fit")
plt.savefig("Altair_wavelength_linear_fit.png", dpi=150, bbox_inches="tight")
plt.close()
average=sum(lambda_altair)/len(lambda_altair)
tss=sum([(s-average)**2 for s in lambda_altair])
rss=sum([(s-p)**2 for s, p in zip(lambda_altair, y)])
r2=1-(rss/tss)
print(r2)
with fits.open("20221013_Altair_60s_corrected.fits") as hdul:
    data=hdul[0].data
stripe=data[:, 2641:2646]
row_means=np.mean(stripe, axis=1)
range=np.arange(len(row_means))
wavelengths=[]
for i in range:
    wavelengths.append(m*i+c)
plt.figure(figsize=(10, 5))
plt.plot(wavelengths, row_means)
plt.xlabel("Wavelength (nm)")
plt.ylabel("Max pixel value")
plt.title("Average pixel value along wavelenghts")
plt.grid(True)
plt.savefig("Altair_60s_wavelengths_spectrum.png", dpi=150, bbox_inches="tight")
plt.close()
altair_data = np.column_stack([wavelengths, row_means])
np.savetxt("Altair_points.csv", altair_data, delimiter=",", header="wavelength_nm,avg_pixel_value", comments="")
print("Altair points saved to Altair_points.csv")
 
lambda_vega=[703.241, 724.517, 692.947, 743.89, 837.761, 849.536, 640.225, 650.653, 614.306, 667.824]
pixels_vega=[2084, 2318, 2002, 2473, 3229, 3324, 1582, 1665, 1376, 1802]
A = np.vstack([pixels_vega, np.ones(len(pixels_vega))]).T
m, c = np.linalg.lstsq(A, lambda_vega, rcond=None)[0]
y=[]
for i in pixels_vega:
    y.append(m*i+c)
plt.scatter(pixels_vega, lambda_vega)
plt.plot(pixels_vega, y)
plt.xlabel("Y position")
plt.ylabel("Max pixel value")
plt.title("Average pixel value along Y axis with linear fit")
plt.savefig("Vega_wavelength_linear_fit.png", dpi=150, bbox_inches="tight")
plt.show()
plt.close()
average=sum(lambda_vega)/len(lambda_vega)
tss=sum([(s-average)**2 for s in lambda_vega])
rss=sum([(s-p)**2 for s, p in zip(lambda_vega, y)])
r2=1-(rss/tss)
print(rss)
print(r2)
with fits.open("20221013_Vega10s_corrected.fits") as hdul:
    data=hdul[0].data
stripe=data[:, 2659:2667]
row_max=np.max(stripe, axis=1)
range=np.arange(len(row_max))
wavelengths=[]
for i in range:
    wavelengths.append(m*i+c)
plt.figure(figsize=(10, 5))
plt.plot(wavelengths, row_max)
plt.xlabel("Wavelength (nm)")
plt.ylabel("Max pixel value")
plt.title("Average pixel value along wavelenghts")
plt.grid(True)
plt.savefig("Vega_10s_wavelengths_spectrum.png", dpi=150, bbox_inches="tight")
plt.show()
plt.close()
vega_data = np.column_stack([wavelengths, row_max])
np.savetxt("Vega_points.csv", vega_data, delimiter=",", header="wavelength_nm,max_pixel_value", comments="")
print("Vega points saved to Vega_points.csv")

files_continuum=['ContinuumLamp_corrected.fits', 'ContinuumLamp.1_corrected.fits', 'ContinuumLamp.2_corrected.fits']
stack=np.array([fits.getdata(f) for f in files_continuum])
median_frame=np.median(stack, axis=0)
header=fits.getheader(files_continuum[0])
fits.writeto('master_continuum.fits', median_frame, header, overwrite=True)
master_continuum=fits.getdata('master_continuum.fits', ext=0)
with fits.open("master_continuum.fits") as hdul:
    data=hdul[0].data
 
stripe_vega=data[:, 2659:2667]
row_means_vega=np.mean(stripe_vega, axis=1)
y_vega=np.arange(len(row_means_vega))
mask_vega=~((y_vega > 2050) & (y_vega < 2200))
spline_vega=UnivariateSpline(y_vega[mask_vega], row_means_vega[mask_vega], s=5e7)
plt.figure(figsize=(10, 5))
plt.plot(y_vega, row_means_vega, color="gray", alpha=0.6, lw=1, label="Raw data")
plt.plot(y_vega, spline_vega(y_vega), color="tab:blue", lw=2, label="Spline fit")
plt.xlabel("Y position")
plt.ylabel("Average pixel value")
plt.title("Average Continuum pixel value along Y axis for Vega")
plt.legend()
plt.grid(True)
plt.savefig("master_continuum_Vega.png", dpi=150, bbox_inches="tight")
plt.show()
plt.close()
 
stripe_altair=data[:, 2641:2646]
row_means_altair=np.mean(stripe_altair, axis=1)
y_altair=np.arange(len(row_means_altair))
mask_altair=~((y_altair > 2050) & (y_altair < 2200))
spline_altair=UnivariateSpline(y_altair[mask_altair], row_means_altair[mask_altair], s=5e7)
plt.figure(figsize=(10, 5))
plt.plot(y_altair, row_means_altair, color="gray", alpha=0.6, lw=1, label="Raw data")
plt.plot(y_altair, spline_altair(y_altair), color="tab:orange", lw=2, label="Spline fit")
plt.xlabel("Y position")
plt.ylabel("Average pixel value")
plt.title("Average Continuum pixel value along Y axis for Altair")
plt.legend()
plt.grid(True)
plt.savefig("master_continuum_Altair.png", dpi=150, bbox_inches="tight")
plt.show()
plt.close()
 
spline_vega_2d=spline_vega(y_vega).reshape(-1, 1)
spline_altair_2d=spline_altair(y_altair).reshape(-1, 1)
normalized_vega=data/spline_vega_2d
normalized_altair=data/spline_altair_2d
fits.writeto("master_continuum_normalized_Vega.fits", normalized_vega, header, overwrite=True)
fits.writeto("master_continuum_normalized_Altair.fits", normalized_altair, header, overwrite=True)
 
with fits.open("20221013_Vega10s_corrected.fits") as hdul:
    data_vega=hdul[0].data
    header_vega=hdul[0].header
vega_flatcorrected=data_vega/normalized_vega
fits.writeto("20221013_Vega10s_flatcorrected.fits", vega_flatcorrected, header_vega, overwrite=True)
print("Saved: 20221013_Vega10s_flatcorrected.fits")
 
with fits.open("20221013_Altair_60s_corrected.fits") as hdul:
    data_altair=hdul[0].data
    header_altair=hdul[0].header
altair_flatcorrected=data_altair/normalized_altair
fits.writeto("20221013_Altair_60s_flatcorrected.fits", altair_flatcorrected, header_altair, overwrite=True)
print("Saved: 20221013_Altair_60s_flatcorrected.fits")
 
lambda_vega=[703.241, 724.517, 692.947, 743.89, 837.761, 849.536, 640.225, 650.653, 614.306, 667.824]
pixels_vega=[2084, 2318, 2002, 2473, 3229, 3324, 1582, 1665, 1376, 1802]
A_vega=np.vstack([pixels_vega, np.ones(len(pixels_vega))]).T
m_vega, c_vega=np.linalg.lstsq(A_vega, lambda_vega, rcond=None)[0]
 
lambda_altair=[703.241, 724.517, 640.225, 692.947, 743.89, 837.761, 849.536, 650.653, 667.824, 614.306]
pixels_altair=[2084, 2318, 1582, 2002, 2473, 3228, 3323, 1665, 1802, 1376]
A_altair=np.vstack([pixels_altair, np.ones(len(pixels_altair))]).T
m_altair, c_altair=np.linalg.lstsq(A_altair, lambda_altair, rcond=None)[0]
 
vega_flatcorrected_stripe=vega_flatcorrected[:, 2659:2665]
row_max_vega_flat=np.mean(vega_flatcorrected_stripe, axis=1)
wavelengths_vega=[m_vega*i+c_vega for i in np.arange(len(row_max_vega_flat))]
plot_mask_vega=~((np.arange(len(row_max_vega_flat)) > 2050) & (np.arange(len(row_max_vega_flat)) < 2200))
plt.figure(figsize=(10, 5))
plt.plot(np.array(wavelengths_vega)[plot_mask_vega], row_max_vega_flat[plot_mask_vega])
plt.xlabel("Wavelength (nm)")
plt.ylabel("Max pixel value")
plt.title("Flat-corrected Vega spectrum")
plt.grid(True)
plt.savefig("Vega_10s_flatcorrected_spectrum.png", dpi=150, bbox_inches="tight")
plt.show()
plt.close()
 
altair_flatcorrected_stripe=altair_flatcorrected[:, 2641:2646]
row_means_altair_flat=np.mean(altair_flatcorrected_stripe, axis=1)
wavelengths_altair=[m_altair*i+c_altair for i in np.arange(len(row_means_altair_flat))]
plot_mask_altair=~((np.arange(len(row_means_altair_flat)) > 2050) & (np.arange(len(row_means_altair_flat)) < 2200))
plt.figure(figsize=(10, 5))
plt.plot(np.array(wavelengths_altair)[plot_mask_altair], row_means_altair_flat[plot_mask_altair])
plt.xlabel("Wavelength (nm)")
plt.ylabel("Average pixel value")
plt.title("Flat-corrected Altair spectrum")
plt.grid(True)
plt.savefig("Altair_60s_flatcorrected_spectrum.png", dpi=150, bbox_inches="tight")
plt.show()
plt.close()

plt.figure(figsize=(10, 5))
plt.plot(np.array(wavelengths_vega)[plot_mask_vega], row_max_vega_flat[plot_mask_vega], label="Flat-corrected")
plt.plot(np.array(wavelengths_vega)[plot_mask_vega], np.max(data_vega[:, 2659:2667], axis=1)[plot_mask_vega], label="Uncorrected", alpha=0.6)
plt.xlabel("Wavelength (nm)")
plt.ylabel("Max pixel value")
plt.title("Vega spectrum comparison")
plt.legend()
plt.grid(True)
plt.savefig("Vega_comparison.png", dpi=150, bbox_inches="tight")
plt.show()
plt.close()

def fit_order7_polynomial(wavelength_nm, flux_obs):
    wavelength_nm = np.asarray(wavelength_nm, dtype=float)
    flux_obs = np.asarray(flux_obs, dtype=float)
    fit_mask = (
        np.isfinite(wavelength_nm)
        & np.isfinite(flux_obs)
        & (flux_obs > 0)
    )
    mean_wavelength_nm = np.mean(wavelength_nm)
    half_range_nm = (np.max(wavelength_nm) - np.min(wavelength_nm)) / 2.0
    x = (wavelength_nm - mean_wavelength_nm) / half_range_nm
    coeffs = np.polyfit(x[fit_mask], flux_obs[fit_mask], 7)
    smooth = np.polyval(coeffs, x)
    return smooth, coeffs, fit_mask, mean_wavelength_nm, half_range_nm


vega_obs = pd.read_csv("Vega_points.csv")
wavelength_obs_nm = vega_obs["wavelength_nm"].values
flux_obs = vega_obs["max_pixel_value"].values
vega_ref = pd.read_excel("20260530_vega_reference spectrum_CALSPEC_STScI.xlsx")
vega_ref.columns = vega_ref.columns.str.strip()
order7_polynom_vega, coeffs_vega, fit_mask_vega, mean_vega, half_range_vega = fit_order7_polynomial(
    wavelength_obs_nm,
    flux_obs
)
plt.figure(figsize=(10, 5))
plt.plot(wavelength_obs_nm, flux_obs, alpha=0.5, label="Raw Vega spectrum")
plt.plot(wavelength_obs_nm, order7_polynom_vega, color="red", label="7th-order polynomial")
plt.scatter(wavelength_obs_nm[fit_mask_vega], flux_obs[fit_mask_vega], s=4, alpha=0.3, label="Points used for fit")
plt.xlabel("Wavelength (nm)")
plt.ylabel("ADU")
plt.title("Smoothed Vega Spectrum")
plt.legend()
plt.grid(True)
plt.savefig("vega_smoothed.png", dpi=150, bbox_inches="tight")
plt.show()
print("Vega 7th-order polynomial coefficients, highest power first:")
print(coeffs_vega)
print("Vega polynomial coordinate:")
print(f"x = (wavelength_nm - {mean_vega}) / {half_range_vega}")
print("Vega fit points used:", np.sum(fit_mask_vega), "of", len(fit_mask_vega))
flux_ref = vega_ref["vega_reference_continuum_flux_erg_s_cm2_A"].values
if len(flux_ref) != len(wavelength_obs_nm):
    ref_wavelength_nm = vega_ref.iloc[:, 0].values
    good_ref = np.isfinite(ref_wavelength_nm) & np.isfinite(flux_ref)
    flux_ref = np.interp(wavelength_obs_nm, ref_wavelength_nm[good_ref], flux_ref[good_ref])
calib_factor = flux_ref / order7_polynom_vega
vega_calibrated = flux_obs * calib_factor
plt.figure(figsize=(10, 5))
plt.plot(wavelength_obs_nm, vega_calibrated, label="Calibrated Vega")
plt.plot(wavelength_obs_nm, flux_ref, alpha=0.8, label="Vega reference")
plt.xlabel("Wavelength (nm)")
plt.ylabel("Flux (erg s^-1 cm^-2 A^-1)")
plt.title("Calibrated Vega Spectrum")
plt.legend()
plt.grid(True)
plt.savefig("vega_calibratedref.png", dpi=150, bbox_inches="tight")
plt.show()
plt.figure(figsize=(10, 5))
plt.plot(wavelength_obs_nm, vega_calibrated, label="Calibrated Vega")
plt.xlabel("Wavelength (nm)")
plt.ylabel("Flux (erg s^-1 cm^-2 A^-1)")
plt.title("Calibrated Vega Spectrum")
plt.legend()
plt.grid(True)
plt.savefig("vega_calibrated.png", dpi=150, bbox_inches="tight")
plt.show()
vega_output = pd.DataFrame({
    "wavelength_nm": wavelength_obs_nm,
    "raw_vega_pixel_intensity": flux_obs,
    "order7_polynom_vega": order7_polynom_vega,
    "vega_reference_continuum_flux_erg_s_cm2_A": flux_ref,
    "calibration_factor_erg_s_cm2_A_per_ADU": calib_factor,
    "vega_calibrated_flux_erg_s_cm2_A": vega_calibrated,
    "used_for_order7_fit": fit_mask_vega,
})
vega_output.to_csv("Vega_intensity_calibrated_order7.csv", index=False)

altair_obs = pd.read_csv("Altair_points.csv")
wavelength_obs_nm = altair_obs["wavelength_nm"].values
flux_obs = altair_obs["avg_pixel_value"].values
altair_ref = pd.read_excel("20260530_altair_reference spectrum_planck_law.xlsx")
altair_ref.columns = altair_ref.columns.str.strip()
order7_polynom_altair, coeffs_altair, fit_mask_altair, mean_altair, half_range_altair = fit_order7_polynomial(
    wavelength_obs_nm,
    flux_obs
)
plt.figure(figsize=(10, 5))
plt.plot(wavelength_obs_nm, flux_obs, alpha=0.5, label="Raw Altair spectrum")
plt.plot(wavelength_obs_nm, order7_polynom_altair, color="red", label="7th-order polynomial")
plt.scatter(wavelength_obs_nm[fit_mask_altair], flux_obs[fit_mask_altair], s=4, alpha=0.3, label="Points used for fit")
plt.xlabel("Wavelength (nm)")
plt.ylabel("ADU")
plt.title("Smoothed Altair Spectrum")
plt.legend()
plt.grid(True)
plt.savefig("altair_smoothed.png", dpi=150, bbox_inches="tight")
plt.show()
print("Altair 7th-order polynomial coefficients, highest power first:")
print(coeffs_altair)
print("Altair polynomial coordinate:")
print(f"x = (wavelength_nm - {mean_altair}) / {half_range_altair}")
print("Altair fit points used:", np.sum(fit_mask_altair), "of", len(fit_mask_altair))
flux_ref = altair_ref["altair_comparable_A7_reference_continuum_flux_erg_s_cm2_A"].values
if len(flux_ref) != len(wavelength_obs_nm):
    ref_wavelength_nm = altair_ref.iloc[:, 0].values
    good_ref = np.isfinite(ref_wavelength_nm) & np.isfinite(flux_ref)
    flux_ref = np.interp(wavelength_obs_nm, ref_wavelength_nm[good_ref], flux_ref[good_ref])
calib_factor = flux_ref / order7_polynom_altair
altair_calibrated = flux_obs * calib_factor
plt.figure(figsize=(10, 5))
plt.plot(wavelength_obs_nm, altair_calibrated, label="Calibrated Altair")
plt.plot(wavelength_obs_nm, flux_ref, alpha=0.8, label="Altair reference")
plt.xlabel("Wavelength (nm)")
plt.ylabel("Flux (erg s^-1 cm^-2 A^-1)")
plt.title("Calibrated Altair Spectrum")
plt.legend()
plt.grid(True)
plt.savefig("altair_calibratedref.png", dpi=150, bbox_inches="tight")
plt.show()
plt.figure(figsize=(10, 5))
plt.plot(wavelength_obs_nm, altair_calibrated, label="Calibrated Altair")
plt.xlabel("Wavelength (nm)")
plt.ylabel("Flux (erg s^-1 cm^-2 A^-1)")
plt.title("Calibrated Altair Spectrum")
plt.legend()
plt.grid(True)
plt.savefig("altair_calibrated.png", dpi=150, bbox_inches="tight")
plt.show()
altair_output = pd.DataFrame({
    "wavelength_nm": wavelength_obs_nm,
    "raw_altair_pixel_intensity": flux_obs,
    "order7_polynom_altair": order7_polynom_altair,
    "altair_reference_continuum_flux_erg_s_cm2_A": flux_ref,
    "calibration_factor_erg_s_cm2_A_per_ADU": calib_factor,
    "altair_calibrated_flux_erg_s_cm2_A": altair_calibrated,
    "used_for_order7_fit": fit_mask_altair,
})
altair_output.to_csv("Altair_intensity_calibrated_order7.csv", index=False)