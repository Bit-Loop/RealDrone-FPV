# `src/audio_aero/` — Forward-Splatted Farassat Formulation 1A Synthesizer (`Core 14`)

Real-time time-domain aeroacoustic synthesis from `64 kHz` BEMT blade-station loads:
- Evaluates **Farassat's Formulation 1A** across $N_{\text{sources}} = 4 \times N_b \times 16$ compact dipoles (`192` stations for a triblade quad) using inertial vector finite differences $\dot{\mathbf{F}}_k(\tau_n)$—retaining both LBM blade-vortex interaction ("prop bark") spikes and rotating/flapping normal variation $\dot{\hat{\mathbf{n}}}_{\text{flap},k}$.
- Forward-splats arrival times $t_{\text{arr},k,n} = \tau_n + r_k/c_0$ (direct + ground-reflection image) with Doppler Jacobian $(1 - M_r)\Delta\tau_{64\text{k}}/\Delta t_{48\text{k}}$ into a 65,536-sample ring via a 4-tap cubic Lagrange fractional-delay kernel, drained at `48 kHz` stereo through `fpv_audio_read`.
