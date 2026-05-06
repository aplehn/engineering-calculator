import numpy as np

def K_f_Bending_eng(S_ut, K_t, r):
    # BENDING OR AXIAL
    # if 50<=S_ut<=250 kpsi
    a_sqrt = 0.246 - 3.08e-3*S_ut + 1.51e-5*S_ut**2 - 2.67e-8*S_ut**3
    q = 1 / (1 + a_sqrt / np.sqrt(r))
    K_f = 1 + q * (K_t - 1)
    return K_f

def K_f_Bending_metric(S_ut, K_t, r):
    # BENDING OR AXIAL
    # if 340<=S_ut<=1700 MPa
    a_sqrt = 1.24 - 2.25e-3*S_ut + 1.60e-6*S_ut**2 - 4.11e-10*S_ut**3
    q = 1 / (1 + a_sqrt / np.sqrt(r))
    K_f = 1 + q * (K_t - 1)
    return K_f

def k_fs_eng(S_ut, K_ts, r):
    # TORSION
    # if 50<=S_ut<=220 kpsi
    a_sqrt = 0.190 - 2.51e-3*S_ut + 1.35e-5*S_ut**2 - 2.67e-8*S_ut**3
    q_s = 1 / (1 + a_sqrt / np.sqrt(r))
    k_fs = 1 + q_s * (K_ts - 1)
    return k_fs

def k_fs_metric(S_ut, K_ts, r):
    # TORSION
    # if 340<=S_ut<=1500 MPa
    a_sqrt = 0.958 - 1.83e-3*S_ut + 1.43e-6*S_ut**2 - 4.11e-10*S_ut**3
    q_s = 1 / (1 + a_sqrt / np.sqrt(r))
    k_fs = 1 + q_s * (K_ts - 1)
    return k_fs

if __name__ == "__main__":
    # Example usage
    S_ut_metric = 625 # MPa
    K_t = 1.67
    K_ts = 1.37
    r_example = 1  # mm

    K_f_bending_metric = K_f_Bending_metric(S_ut_metric, K_t, r_example)
    k_fs_metric = k_fs_metric(S_ut_metric, K_ts, r_example)

    print(f"Notch sensitivity for bending (Metric units): K_f = {K_f_bending_metric:.4f}")
    print(f"Notch sensitivity for torsion (Metric units): k_fs = {k_fs_metric:.4f}")