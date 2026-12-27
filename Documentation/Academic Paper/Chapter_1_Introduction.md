<!-- centred, bold -->
**CHAPTER I**
**INTRODUCTION**

**1.1 INTRODUCTION**

The elbow is important for daily tasks such as eating, dressing and grooming. Injury or disease can reduce the ability to bend and straighten the arm [CITATION NEEDED: review on loss of elbow function after stroke or injury]. Rehabilitation aims to restore this ability through repeated practice of elbow flexion and extension. In the movement recovery stage, the person practises active movement again and again [CITATION NEEDED: clinical source on stages of motor recovery].

More exercise is not always better. Over-exertion during recovery may reduce rehabilitation efficiency and slow progress [CITATION NEEDED: human clinical study on over-exertion during rehabilitation]. Animal studies point in the same direction. In a rat model of stroke, fatigue-controlled treadmill training gave better recovery than forced training (Xu et al. 2020). A later study in rats examined how treadmill training controlled by individual fatigue level acts after stroke (Xu et al. 2026). In mice with spinal cord injury, treadmill exercise helped recovery, but high-intensity exercise lowered endurance and caused more deaths during training (Zhan et al. 2022). These findings come from animals. They cannot be applied directly to people.

Muscle fatigue therefore needs to be monitored during exercise. A common method is to ask the person for a rating of effort, such as the Borg scale (Borg 1982). This study collects a Borg CR-10 rating after each set. Such a rating is a self-report. It is subjective and it arrives only after the set has ended. An objective measure during the movement can add useful information.

Two body signals are suited to this task. Electroencephalography (EEG) records brain signals from the scalp. It can show movement intent through event-related desynchronisation (ERD), a drop in signal power over the motor cortex [CITATION NEEDED: review on ERD during movement]. Electromyography (EMG) records the electrical signals of muscles. It shows muscle activity, and its features change as a muscle tires [CITATION NEEDED: review on surface EMG indicators of muscle fatigue]. A review has described the combined use of EEG and EMG for assessment in rehabilitation (Brambilla et al. 2021).

A digital twin is a computer model of a real system that is kept up to date with data from that system (Committee on Foundational Research Gaps and Future Directions for Digital Twins et al. 2024). Digital twins are also studied in health care (Katsoulakis et al. 2024). A review reports that patient digital twins based on artificial intelligence may help to personalise rehabilitation treatment (Mikołajewska et al. 2024). Chen et al. (2023) updated a motor control model to track how stroke patients adapted during robotic rehabilitation. In one study, models built with each person's own muscle properties predicted joint torque more accurately than generic models (Charles et al. 2020). Zou et al. (2026) proposed a muscle fatigue model for a human digital twin and tested it on elbow flexion and extension in three healthy men.

This study develops a digital twin that follows each participant. Healthy participants repeat elbow flexion and extension while 16-channel EEG and biceps and triceps EMG are recorded. One branch of the system performs movement recognition with three classes: rest, flexion and extension. The other branch gives a fatigue score (f) and a fatigue level of low, moderate or high. A fatigue-weighted fusion joins the two branches. The result drives the digital twin, an operator dashboard and a session database.

In this study, "model-based" means that the digital twin is built from computational models that are fitted to each participant and recalibrated every session. The movement decoders are calibrated on about 40 cued trials. A new fatigue baseline is taken in each session. A k-nearest neighbour (k-NN) fatigue model is trained on the first session of each participant. The fusion weight (α) is updated from the latest fatigue score. The study uses healthy adults as groundwork for later rehabilitation research (A19). The digital twin only monitors and gives feedback. It gives no physical assistance.

**1.2 PROBLEM STATEMENT**

First, movement recognition from one signal is unreliable through a fatiguing session. EMG changes as the muscle tires, so a decoder trained on fresh muscle may become less accurate [CITATION NEEDED: study on the effect of muscle fatigue on EMG pattern recognition]. EEG has a different limit. It can separate rest from movement well [CITATION NEEDED: EEG study on rest versus movement detection]. It separates flexion from extension at the same joint only weakly [CITATION NEEDED: EEG study on flexion versus extension of one joint]. The accuracy may be close to chance level (A20). Neither signal alone is therefore a safe choice for the whole session.

Second, it is not known whether EEG or EMG should be trusted more as fatigue rises. An existing fusion method sets the weight of the EEG decoder with a fixed formula, α = 0.2 + 0.6 f (Ben Abdallah et al. 2025) [to confirm: surname form Ben Abdallah vs BenAbdallah]. The two numbers in the formula were fitted to the data of that study, which had five participants. The formula always gives EEG more weight when the fatigue score is higher. EEG dominance at high fatigue is therefore assumed, not measured. It is also not known whether the same numbers suit other people (A16).

Third, fatigue is usually judged from a subjective Borg CR-10 rating that is given after each set. Over-exertion may therefore be found late. EMG fatigue indices can give a measure during movement, but joint angle and load also affect them [CITATION NEEDED: study on the effect of joint angle and load on EMG spectral features]. The existing k-NN fatigue model used EMG only (Ben Abdallah et al. 2025). It was tested on five participants with an armband that sampled at 200 Hz. A fatigue measure that uses both muscle and brain information has not been established for this task [CITATION NEEDED: literature review showing this research gap].

**1.3 RESEARCH OBJECTIVES**

This study has three objectives, and each objective answers one of the problems above:

i. To develop a hybrid EEG–EMG movement recognition model that classifies rest, flexion and extension through fatigue-weighted probability fusion, and shows the result in real time through a digital twin and operator dashboard.

ii. To determine the dominant signal (EEG or EMG) at low, moderate and high fatigue levels.

iii. To develop a fatigue score (f) model that combines EMG fatigue features with an EEG ERD feature to classify the fatigue level (low, moderate, high).

The first objective is measured with accuracy, the F1 score of each class, the confusion matrix and the decision delay. The fused model is compared with the EMG-only and EEG-only decoders. The end-to-end system latency is required to be below 500 ms. The full reaction time, which includes the time needed to fill a signal window, is reported beside it. For the second objective, the accuracy of each decoder is measured at each fatigue level. The formula for α from the earlier study is also compared with a fixed value of α = 0.5. The third objective is measured with accuracy, macro F1 score and the Spearman correlation between the fatigue score and the Borg rating. A model with EMG features only is compared with a model that uses both EMG and ERD features. The link between ERD and fatigue is a hypothesis of this study and is not yet confirmed (A8).

**1.4 RESEARCH SCOPE**

Table 1.1 summarises the scope of the research. The details are given in the sub-sections that follow.

Table 1.1  Summary of research scope

| Item | Scope |
|---|---|
| Participants | 10–20 healthy adults (planned), two or three sessions each |
| Movement | Elbow flexion and extension of the right arm |
| Signals | 16-channel EEG and two-channel EMG |
| Movement recognition | Rest, flexion, extension |
| Fatigue level | Low, moderate, high |
| Outputs | Digital twin, operator dashboard, session database, lifetime report |

**1.4.1 Participants**

The study plans to recruit 10–20 healthy adults [to confirm: age range and inclusion/exclusion criteria]. Each participant attends two or three sessions on different days. Participants are identified only by coded IDs, such as P01. The right arm, which is the dominant arm, is used (A24). Ethics approval is required before any recording, and it may still be pending [to confirm: status of ethics approval].

**1.4.2 Signals and Equipment**

EEG is recorded with a g.tec g.Nautilus PRO system. It uses 16 active gel electrodes over the sensorimotor area, with an earlobe reference. The planned sampling rate is 500 Hz (A23) [to confirm: sampling rate and channel count against the device manual]. The 16 sites are:

FC3, FC1, FC2, FC4, C5, C3, C1, Cz, C2, C4, C6, CP3, CP1, CPz, CP2 and CP4.

EMG is recorded on a separate device [to confirm: EMG device model]. Bipolar electrodes are placed on the biceps brachii and triceps brachii. The sampling rate is at least 1000 Hz (A7). The EEG, EMG and event marker streams are synchronised with Lab Streaming Layer (LSL), so that they share one clock (A5).

**1.4.3 Movement and Protocol**

The three classes are rest, flexion and extension. Arrows on the screen cue flexion and extension, and a "+" sign cues rest. Each session starts with a 90 s rest baseline. About 40 cued calibration trials follow. The participant then performs sets of ten repetitions at a pace set by a metronome. A Borg CR-10 rating is given after each set. The fatiguing sets stop when the rating is 8 or higher, when the participant asks to stop, or when there is any pain. In the recovery stage of the session, rest periods of 1, 2 and 5 min are each followed by five repetitions.

The load, pace, posture, range of motion, electrode sites and arm are held constant. The upper arm is supported during the movement.

**1.4.4 Data Sources**

Three kinds of data are used, each for a different purpose:

i. Own recordings. These are the only data used for the results of this study.
ii. Public datasets. Biomed_SPC (Galdieri et al. 2025) and the dataset of Kueper et al. (2024) are used for development checks and verification only. They are not used to answer the research objectives.
iii. Synthetic simulator. It is used only to verify that the program code works correctly. Its output is not used to answer the research objectives.

**1.4.5 Outputs**

The first output is the digital twin with its operator dashboard. The dashboard shows the recognised movement, the fatigue level and alerts. The arm angle of the digital twin only illustrates the recognised movement and is not measured (A48). The second output is the session database. It stores each session and supports a lifetime report of the history of each participant.

**1.4.6 Limitations**

The study has the following limitations:

i. Only healthy adults take part, so the results cannot be applied directly to patients (A19).
ii. The sample is small, so the statistical results are preliminary.
iii. The Borg rating is subjective. The mapping of ratings 0–3, 4–6 and 7–10 to low, moderate and high is a choice made in this study (A13).
iv. The k-NN model is trained on one labelled session for each participant, and its accuracy may change between days (A15).
v. The system gives no physical assistance.
vi. Some hardware details and ethics approval are still pending.

**REFERENCES**

Ben Abdallah, I., Bouteraa, Y. & Alotaibi, A. 2025. A hybrid EMG–EEG interface for robust intention detection and fatigue-adaptive control of an elbow rehabilitation robot. *Scientific Reports* 15(1): 40895.

Borg, G.A.V. 1982. Psychophysical bases of perceived exertion. *Medicine & Science in Sports & Exercise* 14(5): 377-381.

Brambilla, C., Pirovano, I., Mira, R.M., Rizzo, G., Scano, A. & Mastropietro, A. 2021. Combined use of EMG and EEG techniques for neuromotor assessment in rehabilitative applications: a systematic review. *Sensors* 21(21): 7014.

Charles, J.P., Grant, B., D'Août, K. & Bates, K.T. 2020. Subject-specific muscle properties from diffusion tensor imaging significantly improve the accuracy of musculoskeletal models. *Journal of Anatomy* 237(5): 941-959.

Chen, Y., Wang, W., Diao, J., Wang, D., Jian, Z., Wang, Y. & Jiang, Z. 2023. Digital-twin-based patient evaluation during stroke rehabilitation. *Proceedings of the ACM/IEEE 14th International Conference on Cyber-Physical Systems*, hlm. 22-33.

Committee on Foundational Research Gaps and Future Directions for Digital Twins et al. 2024. *Foundational Research Gaps and Future Directions for Digital Twins*. Washington, DC: National Academies Press.

Galdieri, F., Ortiz, M., Esposito, A., Iáñez Martínez, E., Azorin, J.M. & Arpaia, P. 2025. Biomed_SPC: measuring SMR during active and resistive movement. Mendeley Data. https://doi.org/10.17632/zmrbzpnggr.1

Katsoulakis, E., Wang, Q., Wu, H., Shahriyari, L., Fletcher, R., Liu, J., Achenie, L., Liu, H., Jackson, P., Xiao, Y., Syeda-Mahmood, T., Tuli, R. & Deng, J. 2024. Digital twins for health: a scoping review. *npj Digital Medicine* 7(1): 77.

Kueper, N., Chari, K., Bütefür, J., Habenicht, J., Rossol, T., Kim, S.K., Tabie, M., Kirchner, F. & Kirchner, E.A. 2024. EEG and EMG dataset for the detection of errors introduced by an active orthosis device. *Frontiers in Human Neuroscience* 18: 1304311.

Mikołajewska, E., Masiak, J. & Mikołajewski, D. 2024. Applications of artificial intelligence-based patient digital twins in decision support in rehabilitation and physical therapy. *Electronics* 13(24): 4994.

Xu, Y., Yao, Y., Lyu, H., Ng, S., Xu, Y., Poon, W.S., Zheng, Y., Zhang, S. & Hu, X. 2020. Rehabilitation effects of fatigue-controlled treadmill training after stroke: a rat model study. *Frontiers in Bioengineering and Biotechnology* 8: 590013.

Xu, Y., Peng, Y., Yao, Y., Fan, X., Wang, M., Gao, F., Sawan, M., Zhang, S. & Hu, X. 2026. Post-stroke rehabilitative mechanisms in individualized fatigue level–controlled treadmill training in rats. *Neural Regeneration Research* 21(10): 4924-4932.

Zhan, Z., Pan, L., Zhu, Y., Wang, Y., Zhao, Q., Liu, Y., Li, S., Wang, H., Yang, C., Yu, L., Yin, Y. & Tan, B. 2022. Moderate-intensity treadmill exercise promotes mTOR-dependent motor cortical neurotrophic factor expression and functional recovery in a murine model of crush spinal cord injury (SCI). *Molecular Neurobiology* 60(2): 960-978.

Zou, K., Ma, X., Zhang, Y., Yuan, W., Chen, Y., Wu, X., Chen, J., Chen, F. & Xi, N. 2026. Development of human digital twin with muscle fatigue. *Proceedings of the 2026 IEEE 16th International Conference on CYBER Technology in Automation, Control, and Intelligent Systems (CYBER)*, hlm. 257-262.
