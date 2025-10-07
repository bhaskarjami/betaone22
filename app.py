import serial
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from scipy.fft import fft

def run_visualizer():
    # Configuration
    SERIAL_PORT = 'COM10'  # Change to your actual port
    BAUD_RATE = 115200
    SAMPLE_RATE = 1000
    N_FFT = 256
    MIC_TO_ANALYZE = 0

    try:
        ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
        print("Waiting for Arduino...")
        while True:
            line = ser.readline().decode().strip()
            if line == "READY":
                break
        print("Arduino ready!")
    except Exception as e:
        print(f"Serial error: {e}")
        return

    # Buffers
    time_series = np.zeros(N_FFT)
    freqs = np.fft.fftfreq(N_FFT, 1 / SAMPLE_RATE)[:N_FFT // 2]
    mic_values = np.zeros((2, 4))

    # Plots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    heatmap = ax1.imshow(mic_values, cmap='coolwarm', vmin=-16000, vmax=16000)
    ax1.set_xticks([0, 1, 2, 3])
    ax1.set_yticks([0, 1])
    ax1.set_xticklabels(["Mic1", "Mic2", "Mic3", "Mic4"])
    ax1.set_yticklabels(["Mic5-8", "Mic1-4"])
    ax1.set_title("Microphone Array Heatmap")

    fft_line, = ax2.plot(freqs, np.zeros(N_FFT // 2))
    ax2.set_xlim(0, 1000)
    ax2.set_ylim(0, 15000)
    ax2.set_xlabel('Frequency (Hz)')
    ax2.set_ylabel('Amplitude')
    ax2.set_title(f'Frequency Spectrum (Mic{MIC_TO_ANALYZE + 1})')
    ax2.grid(True)

    def update(frame):
        nonlocal time_series
        try:
            line = ser.readline().decode().strip()
            if line:
                values = list(map(int, line.split('\t')))
                if len(values) == 8:
                    mic_matrix = np.array([values[0:4], values[4:8]])
                    heatmap.set_data(mic_matrix)

                    time_series = np.roll(time_series, -1)
                    time_series[-1] = values[MIC_TO_ANALYZE]

                    fft_vals = np.abs(fft(time_series)[:N_FFT // 2])
                    fft_line.set_ydata(fft_vals)
        except Exception as e:
            print("Error:", e)

        return heatmap, fft_line

    ani = FuncAnimation(fig, update, interval=50, blit=True)
    plt.tight_layout()
    plt.show()
