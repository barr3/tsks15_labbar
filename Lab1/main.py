from SignalGenerator import SignalGenerator
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
    

def single_tone_H_matrix(sg, melody_id, pitch_mismatch):
    melody=sg.get_melody(melody_id)
    K = sg.nr_note_samples 
    K_div_10 = K // 10 # Reduce the sample size
    time_range = np.arange(K_div_10) / sg.sampling_frequency

    H_matrices = []
    for note in melody:
        f = sg.note2frequency(note) * pitch_mismatch
        H = np.column_stack([np.cos(2 * np.pi * f * time_range), np.sin(2 * np.pi * f * time_range)])
        H_matrices.append(H)

    H_full = np.vstack(H_matrices)
    return H_full

def single_tone_classifier(sg, observed_melody, snr):
    nr_hypotheses = sg.nr_hypotheses
    K = sg.nr_note_samples
    K_div_10 = K // 10
    pause_length = len(sg.pause)
    N = len(sg.get_melody(0))

    errors = np.zeros(nr_hypotheses)

    for j in range(nr_hypotheses):
        melody_id = j // 2
        pitch_mismatch = sg.pitch_mismatches[j % 2]

        H_j = single_tone_H_matrix(sg, melody_id, pitch_mismatch)

        for n in range(N):
            start_id = n * (K + pause_length)
            end_id = start_id + K_div_10
            

            if end_id > len(observed_melody):
                continue

            yn = observed_melody[start_id:end_id]
            H_n = H_j[n * K_div_10 : (n + 1) * K_div_10, :]

            projection = H_n.T @ yn
            errors[j] += np.sum(yn**2) - (1 / K_div_10) * np.sum(projection**2)
            #errors[j] += np.sum(yn**2) - 0.5 * np.sum(projection**2) / (K_div_10 / 2)

    best_hypothesis = np.argmin(errors)
    melody_index = best_hypothesis // 2
    pitch_mismatch = sg.pitch_mismatches[best_hypothesis % 2]

    return melody_index, pitch_mismatch
    

def triple_tone_H_matrix(sg, melody_id, pitch_mismatch):
    melody = sg.get_melody(melody_id)
    K = sg.nr_note_samples
    K_div_10 = K // 10
    time_range = np.arange(K_div_10) / sg.sampling_frequency

    H_matrices = []

    for note in melody:
        f = sg.note2frequency(note) * pitch_mismatch

        H = np.column_stack([
            np.cos(2 * np.pi * f * time_range), np.sin(2 * np.pi * f * time_range),
            np.cos(2 * np.pi * 3 * f * time_range), np.sin(2 * np.pi * 3 * f * time_range),
            np.cos(2 * np.pi * 5 * f * time_range), np.sin(2 * np.pi * 5 * f * time_range)
        ])

        H_matrices.append(H)

    H_full = np.vstack(H_matrices)
    return H_full


def triple_tone_classifier(sg, observed_melody, snr):
    nr_hypotheses = sg.nr_hypotheses
    K = sg.nr_note_samples
    K_div_10 = K // 10
    pause_length = len(sg.pause)
    N = len(sg.get_melody(0))

    errors = np.zeros(nr_hypotheses)

    for j in range(nr_hypotheses):
        melody_id = j // 2
        pitch_mismatch = sg.pitch_mismatches[j % 2]

        H_j = triple_tone_H_matrix(sg, melody_id, pitch_mismatch)
    

        for n in range(N):
            start_index = n * (K + pause_length)
            end_index = start_index + K_div_10

            if end_index > len(observed_melody):
                continue

            yn = observed_melody[start_index:end_index]
            H_n = H_j[n * K_div_10 : (n + 1) * K_div_10, :]

            projection = H_n.T @ yn
            errors[j] += np.sum(yn ** 2) - (1 / K_div_10) * np.sum(projection ** 2)
            #errors[j] += np.sum(yn**2) - 0.5 * np.sum(projection**2) / (K_div_10 / 2)


    best_hypothesis = np.argmin(errors)
    melody_index = best_hypothesis // 2
    pitch_mismatch = sg.pitch_mismatches[best_hypothesis % 2]

    return melody_index, pitch_mismatch

def monte_carlo_simulation():
    sg = SignalGenerator()

    #single_or_triple_tone = 1

    sim_nr = 1000 #number of simulations 
    c_id = -1
    c_mismatch = -1
    nr_of_notes_generator = [1, 3, 1, 3]
    nr_of_notes_classifier = [1, 1, 3, 3]


    for run in range(4):
        success_list = []
        SNR_DB_list = []
        classification_sum = 0
        for SNR_DB in tqdm(range(-50, 0, 10)):
            melodies, ids, mismatches = sg.generate_random_melodies(sim_nr, SNR_DB, nr_of_notes_generator[run])
            errors = 0
            for melody_index in range(sim_nr):
                obs = melodies[melody_index]
                if nr_of_notes_classifier[run] == 1:
                    c_id, c_mismatch = single_tone_classifier(sg, obs, SNR_DB)
                elif nr_of_notes_classifier[run] == 3:
                    c_id, c_mismatch = triple_tone_classifier(sg, obs, SNR_DB)
                
                if c_id != ids[melody_index] or c_mismatch != mismatches[melody_index]:
                    #classification_sum += 1 / sim_nr
                    errors += 1

            misclassification_rate = errors / sim_nr
            SNR_DB_list.append(SNR_DB)
            success_list.append(misclassification_rate)
            #classification_sum = 0
            errors = 0

        print(f"{SNR_DB_list=}")
        print(f"{success_list=}")

        plt.figure()
        plt.plot(SNR_DB_list, success_list)
        if run == 0:
            plt.title("Singe Tone melody with single tone classifier")
            img_name = "single_tone_single_detector"
        elif run == 1:
            plt.title("Three tone melody with single tone classifier")
            img_name = "three_tone_single_detector"
        elif run == 2:
            plt.title("Single Tone melody with three tone classifier")
            img_name = "single_tone_three_detector"
        elif run == 3:
            plt.title("Three tone melody with three tone classifier")
            img_name = "triple_tone_three_detector"

        plt.xlabel("SNR")
        plt.ylabel("Misclassification")
        plt.savefig(img_name)
        plt.show()
        

monte_carlo_simulation()


#SNR = -20
#sg = SignalGenerator()
#nr_errors = 0
##
#for _ in range(1000): 
#    melody, idx, mismatch = sg.generate_random_melody(SNR, 1)
#    #print(melody)
#
#    melody_index, pitch_mismatch = single_tone_classifier(sg, melody, SNR)
#    #melody_index, pitch_mismatch = triple_tone_classifier(sg, melody, SNR)
#
#
#    #print(f"Melody index guess: {melody_index}. True melody index: {idx}.")
#    #print(f"Pitch mismatch guess: {mismatch}. True pitch mismatch: {mismatch}")
#
#    if (idx != melody_index) or (mismatch != pitch_mismatch):
#        nr_errors += 1
#
#print(f"Number of total errors: {nr_errors}")
def single_tone_classifier_debug(sg, observed_melody):
    nr_hypotheses = sg.nr_hypotheses
    K = sg.nr_note_samples
    K_div_10 = K // 10
    pause_length = len(sg.pause)
    N = len(sg.get_melody(0))

    errors = np.zeros(nr_hypotheses)

    for j in range(nr_hypotheses):
        melody_id = j // 2
        pitch_mismatch = sg.pitch_mismatches[j % 2]

        H_j = single_tone_H_matrix(sg, melody_id, pitch_mismatch)

        for n in range(N):
            start_index = n * (K + pause_length)
            end_index = start_index + K_div_10
            if end_index > len(observed_melody):
                # store a large error so hyp is disfavored if incomplete
                errors[j] += 1e9
                continue

            yn = observed_melody[start_index:end_index]
            H_n = H_j[n * K_div_10 : (n + 1) * K_div_10, :]

            proj = H_n.T @ yn
            # keep the same score formula you used
            errors[j] += np.sum(yn**2) - (1 / K_div_10) * np.sum(proj**2)

    # Print some diagnostics
    print("len(observed_melody):", len(observed_melody))
    print("K, K_div_10, pause_length, N:", K, K_div_10, pause_length, N)
    expected_len = N * K + (N - 1) * pause_length
    print("expected approx length (N*K + (N-1)*pause):", expected_len)
    return errors


#sg = SignalGenerator()
## generate just one melody, SNR=60 dB, try 3 notes so there's pauses if generator uses them
#melodies, ids, mismatches = sg.generate_random_melodies(1, 60, 3)
#obs = melodies[0]
#true_id = ids[0]
#true_mismatch = mismatches[0]
#print("true_id, true_mismatch:", true_id, true_mismatch)
## call your classifier but make it return the full errors vector
#err_vec = single_tone_classifier_debug(sg, obs)   # see function below
#print("errors (all):", err_vec)
#print("best (argmin):", np.argmin(err_vec), "best (argmax):", np.argmax(err_vec))

