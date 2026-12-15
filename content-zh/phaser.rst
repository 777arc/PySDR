.. _phaser-chapter:

####################
相控阵开发平台实战
####################

.. raw:: html
   :file: includes/navigation.html

在本章中，我们将学习如何使用 Analog Devices（ADI）推出的 `Phaser 相控阵开发平台 <https://wiki.analog.com/resources/eval/user-guides/circuits-from-the-lab/cn0566>`_ （CN0566，也称 ADALM-PHASER）。
Phaser 是一款低成本的 8 通道相控阵 SDR，工作频率在 10.25 GHz 左右，主要由一台 PlutoSDR、一块树莓派（Raspberry Pi）和两片 ADAR1000 波束成形器组成。
我们会先介绍如何配置和校准 Phaser，然后通过几个例子来学习如何使用 Python 进行波束成形。
如果你手头没有 Phaser 也没关系，你可以通过本章中的截图和动画来看看这些例子的运行结果。

.. image:: ../_images/phaser_on_tripod.png
   :scale: 60 %
   :align: center
   :alt: 安装在三脚架上的 Phaser（CN0566），由 Analog Devices 推出。

************************
硬件概述
************************

.. image:: ../_images/phaser_front_and_back.png
   :scale: 40 %
   :align: center
   :alt: Phaser 的正面和背面。

相控阵和其他一些元器件都集成在 Phaser 的一块电路板上，电路板的一侧插着一块树莓派，另一侧则固定着一台 Pluto。
下图展示了 Phaser 的方框图，有这么几点值得注意。

1. 虽然看起来像是一个由 32 个阵元组成的二维阵列，但实际上它是一个只有 8 个阵元的一维阵列。
2. 我们用到了 Pluto 的两个接收通道（第二个通道使用 U.FL 接头）。
3. 借助板载的本振（LO），我们可以将接收到的 10.25 GHz 左右的信号下变频到 2 GHz 左右，这样 Pluto 就可以接收到它了。
4. 每片 ADAR1000 都有 4 个增益可调的移相器，4 个通道的信号会先相加，再送给 Pluto。
5. 也就是说，Phaser 实际上包含两个 “子阵列”（Subarray），每个子阵列都有 4 个通道。
6. 图中省略了树莓派用来控制 Phaser 上各个元器件的 GPIO 和串行通信信号。

.. image:: images/phaser_components_zh.svg
   :scale: 40 %
   :align: center
   :alt: Phaser 的硬件组成，包括 ADF4159、LTC5548 和 ADAR1000 等。

我们先不考虑 Phaser 的发射部分，因为本章中我们只会用 HB100 作为测试用的发射机。
ADF4159 是一个频率合成器（Frequency Synthesizer），它能产生频率高达 13 GHz 的单音信号，也就是我们所说的本振信号。
这个信号会被送入一个混频器（Mixer）LTC5548，它既可以用来上变频，也可以用来下变频，这里我们用它来做下变频。
具体而言，混频器将本振信号和一个频率在 2 GHz 到 14 GHz 之间的信号相乘，从而实现频移。
下变频之后的信号频率可以在直流（DC）到 6 GHz 之间，本章中我们希望将其下变频到 2 GHz 左右。

ADAR1000 是一个 4 通道的模拟波束成形器（Analog Beamformer），因此 Phaser 一共用到了两片 ADAR1000。
每个通道的相移和增益都可以单独调整。对于这里的单音信号，改变相位就相当于改变了信号的延时。
这样一来，我们就可以先对各个通道的信号进行延时和衰减，再在模拟域将它们相加（得到一路信号）。
在 Phaser 上，每片 ADAR1000 输出的这一路信号经过下变频之后，都会由 Pluto 的一个通道接收。
借助树莓派，我们可以实时调整这 8 个通道的相位和增益来实现波束成形。
另外，你也可以利用 Pluto 的两个接收通道进行数字波束成形和阵列信号处理，这一点我们会在本章后面介绍单脉冲跟踪时用到。

如果你感兴趣的话，下面还有一张稍微详细一些的方框图。

.. image:: images/phaser_detailed_block_diagram_zh.svg
   :scale: 80 %
   :align: center
   :alt: Phaser（CN0566）的详细方框图。


************************
准备 SD 卡
************************

这里我们假设你直接使用 Phaser 上的树莓派（接上显示器、键盘和鼠标）。
这样一来，安装过程就简单多了，因为 Analog Devices 提供了一个基于 Raspberry Pi OS 的 SD 卡镜像，里面已经安装好了我们所需要的全部驱动和软件。
你可以在 `这里 <https://wiki.analog.com/resources/tools-software/linux-software/kuiper-linux>`_ 下载镜像，并查看如何将其写入 SD 卡。

************************
连接硬件
************************

1. 将 Pluto **中间** 的那个 Micro-USB 接口连接到树莓派上。
2. 如果你打算使用三脚架，小心地将它拧到 Phaser 的三脚架安装孔上。
3. 将 HDMI 显示器、USB 键盘和 USB 鼠标连接到树莓派上。
4. 通过 Phaser（CN0566）上的 USB Type-C 接口同时给树莓派和 Phaser 供电。请注意，**不要** 将电源接到树莓派的 USB Type-C 接口上。

************************
软件安装
************************

使用刚才写好镜像的 SD 卡启动树莓派，并用默认的用户名和密码登录（两者都是 :code:`analog`）。
建议你在终端中执行以下命令。

.. code-block:: bash

 wget https://github.com/mthoren-adi/rpi_setup_stuff/raw/main/phaser/phaser_sdcard_setup.sh
 sudo chmod +x phaser_sdcard_setup.sh
 ./phaser_sdcard_setup.sh
 sudo reboot

 sudo raspi-config

如果在配置 Phaser 的过程中遇到困难，可以参考 Analog Devices 提供的 `Phaser 快速入门指南 <https://wiki.analog.com/resources/eval/user-guides/circuits-from-the-lab/cn0566/quickstart>`_ 。

************************
确定 HB100 的发射频率
************************

.. image:: ../_images/phaser_hb100.png
   :scale: 50 %
   :align: center
   :alt: Phaser 随附的 HB100 多普勒雷达模块。

Phaser 随附的 HB100 是一个低成本的多普勒雷达模块，它会在 10 GHz 左右持续发射一个单音信号，正好可以用作我们的测试发射机。
你可以用两节 5 号电池（AA）或是调到 3 V 的台式电源为它供电，通电后红色的 LED 会常亮。

由于 HB100 使用的射频元器件比较便宜，不同 HB100 的发射频率可能相差几百 MHz。
而 Pluto 一次能接收的信号带宽最大也只有 56 MHz！
因此，为了知道下变频器和 Pluto 分别应该调到什么频率，我们得先弄清楚自己手头的这块 HB100 到底在哪个频率上发射。

Analog Devices 提供了一个示例程序，它会一边扫频一边做 FFT，在频谱中寻找 HB100 对应的那个尖峰。
确保 HB100 已经通电，并且放在 Phaser 附近，然后在终端中运行下面的程序。

.. code-block:: bash

 cd ~/pyadi-iio/examples/phaser
 python phaser_find_hb100.py

运行完之后，当前目录下应该会多出一个名为 :code:`hb100_freq_val.pkl` 的文件，里面保存了 HB100 的发射频率（单位为 Hz），我们在下一步会用到它。
由于这个文件是用 Python 的 pickle 模块保存的，所以没法直接用文本编辑器查看里面的数值。

************************
校准相控阵
************************

最后，我们还需要校准一下相控阵。
校准时需要将 HB100 放在阵列的正前方（Boresight，即 0° 的方向）。
HB100 上贴有条形码的那一面是发射信号的一面，所以请在距离 Phaser 几英尺的地方，将这一面正对着 Phaser 的中心。
等校准完之后，你就可以试着把 HB100 放到不同的角度，或是改变它的朝向了。现在先保持这个姿势，运行下面的校准程序。

.. code-block:: bash

 python phaser_examples.py cal

这时同一个目录下又会多出两个 pickle 文件，分别是 :code:`phase_cal_val.pkl` 和 :code:`gain_cal_val.pkl`。
这两个文件中各保存了一个长度为 8 的数组，分别对应校准这 8 个通道时需要对相位和增益做的微调。
由于生产过程中存在差异，每台 Phaser 的校准值都不一样。即使是同一台 Phaser，多运行几次校准程序，得到的数值也会有些许差异，这是正常的。

************************
运行自带的示例程序
************************

现在我们已经知道了 HB100 的发射频率，也校准好了 Phaser，可以试着运行一下 Analog Devices 提供的示例程序了。

.. code-block:: bash

 python phaser_gui.py

勾选窗口左下角的 “自动刷新数据”（Auto Refresh Data），程序就会开始运行。
如果此时你手里的 HB100 正好位于 Phaser 的正前方，你应该会看到类似下图的结果。

.. image:: ../_images/phaser_gui.png
   :scale: 50 %
   :align: center
   :alt: Analog Devices 提供的 Phaser 图形界面示例程序。

************************
在 Python 中使用 Phaser
************************

接下来我们就要动手写 Python 代码了。如果你没有 Phaser，也可以通过本节的截图和动画看看运行这些代码会得到什么样的结果。

初始化 Phaser 和 Pluto
##############################

下面的 Python 代码用来初始化 Phaser 和 Pluto。
在此之前，你应该已经完成了前面的扫频和校准步骤，得到了 3 个 pickle 文件。
请确保你在这 3 个文件所在的目录下运行下面的 Python 脚本。

这里要设置的参数比较多，一时没看懂每一行代码的含义也没关系。
你只需要知道，我们将 Pluto 的采样率设为 30 MHz，手动把接收增益设得很低，并且把 Phaser 上所有阵元的增益设为相同的值，让波束指向阵列的正前方（0°）。

.. code-block:: python

 import time
 import sys
 import matplotlib.pyplot as plt
 import numpy as np
 import pickle
 from adi import ad9361
 from adi.cn0566 import CN0566

 phase_cal = pickle.load(open("phase_cal_val.pkl", "rb"))
 gain_cal = pickle.load(open("gain_cal_val.pkl", "rb"))
 signal_freq = pickle.load(open("hb100_freq_val.pkl", "rb"))
 d = 0.014  # 阵元间距，单位为米

 phaser = CN0566(uri="ip:localhost")
 sdr = ad9361(uri="ip:192.168.2.1")
 phaser.sdr = sdr
 print("已连接到 PlutoSDR 和 CN0566！")

 time.sleep(0.5) # Analog Devices 建议在这里等 0.5 秒

 phaser.configure(device_mode="rx")

 # HB100 的信号通常很强，所以我们将所有阵元的增益都设为满量程的一半左右
 gain = 64 # 约为满量程的一半
 for i in range(8):
     phaser.set_chan_gain(i, gain, apply_cal=False)

 # 让波束指向阵列的正前方（0°）
 phaser.set_beam_phase_diff(0.0)

 # SDR 的其他一些设置，这里不必深究
 sdr._ctrl.debug_attrs["adi,frequency-division-duplex-mode-enable"].value = "1"
 sdr._ctrl.debug_attrs["adi,ensm-enable-txnrx-control-enable"].value = "0" # 禁用引脚控制，以便通过 SPI 切换状态
 sdr._ctrl.debug_attrs["initialize"].value = "1"
 sdr.rx_enabled_channels = [0, 1] # 启用 Rx1 和 Rx2
 sdr._rxadc.set_kernel_buffers_count(1) # 这样就不需要清空存有旧数据的缓冲区了
 sdr.tx_hardwaregain_chan0 = int(-80) # 确保两个发射通道的信号都被充分衰减（或关闭发射通道）
 sdr.tx_hardwaregain_chan1 = int(-80)

 # 这些都是我们之前见过的 PlutoSDR 的基本设置
 sample_rate = 30e6
 sdr.sample_rate = int(sample_rate)
 sdr.rx_buffer_size = int(1024)  # 每个缓冲区中的采样点数
 sdr.rx_rf_bandwidth = int(10e6)  # 模拟滤波器的带宽

 # 手动设置增益，关闭自动增益控制，这样在扫描时才能看出峰值和零陷
 sdr.gain_control_mode_chan0 = "manual"
 sdr.gain_control_mode_chan1 = "manual"
 sdr.rx_hardwaregain_chan0 = 10 # 单位为 dB，最低增益为 0 dB。HB100 的信号很强
 sdr.rx_hardwaregain_chan1 = 10 # 单位为 dB

 sdr.rx_lo = int(2.2e9) # 将 Pluto 调谐到这个频率

 # 设置 Phaser 的锁相环（板载的 ADF4159），将 HB100 的信号下变频到 2.2 GHz 附近
 offset = 1000000 # 稍微偏移一点儿，避开 0 Hz 处的直流尖峰
 phaser.lo = int(signal_freq + sdr.rx_lo - offset)


使用 Pluto 接收 IQ 采样点
################################

至此，Phaser 和 Pluto 就都配置好了，我们可以开始用 Pluto 接收数据了。
我们先从两个通道各接收 1024 个 IQ 采样点，然后分别对这两组采样点做 FFT。

.. code-block:: python

 # 接收一批采样点（数量由 rx_buffer_size 决定），别忘了我们在同时使用两个接收通道
 data = sdr.rx()

 # 做 FFT
 PSD0 = 10*np.log10(np.abs(np.fft.fftshift(np.fft.fft(data[0])))**2)
 PSD1 = 10*np.log10(np.abs(np.fft.fftshift(np.fft.fft(data[1])))**2)
 f = np.linspace(-sample_rate/2, sample_rate/2, len(data[0]))

 # 从时域图中看看能否收到 HB100 的信号，以及增益是否过高而导致了饱和
 plt.subplot(2, 1, 1)
 plt.plot(data[0].real) # 只画出实部
 plt.plot(data[1].real)
 plt.xlabel("采样点序号")
 plt.ylabel("ADC 输出")

 # 从功率谱密度图中找到 HB100 的信号，并确认两个通道都工作正常
 plt.subplot(2, 1, 2)
 plt.plot(f/1e6, PSD0)
 plt.plot(f/1e6, PSD1)
 plt.xlabel("频率 [MHz]")
 plt.ylabel("信号强度 [dB]")
 plt.tight_layout()
 plt.show()

你看到的结果取决于 HB100 有没有通电，以及它朝向哪个方向。
如果你在距离 Phaser 几英尺的地方，将 HB100 对准 Phaser 的中心，应该会看到类似下图的结果。

.. image:: images/phaser_rx_psd_zh.svg
   :scale: 100 %
   :align: center
   :alt: Pluto 两个接收通道的时域波形和频谱，0 Hz 附近有一个很明显的尖峰。

注意看 0 Hz 附近那个很高的尖峰。旁边还有一个小尖峰，比前者低了大约 40 dB，可以忽略不计。
上面的时域图画出了两个通道接收到的 IQ 采样点的实部。你手里 HB100 的位置稍有变化，两路信号的相对幅度也会随之发生变化。

使用 Phaser 进行波束成形
##############################

接下来，我们来扫描一下相位！
在下面的代码中，我们会以 2° 为步长，从 -180° 扫到 180°（不包含 180°）。
请注意，这里的角度指的是相邻两个通道之间的 **相位差** 。那么，在给定的相位差下，波束到底指向哪个方向呢？
只要知道光速、下变频之前信号的频率以及 Phaser 的阵元间距，我们就可以算出每个相位差所对应的信号到达角（Angle of Arrival, AoA）。

回忆一下，相邻两个阵元接收到的信号之间的相位差为

.. math::

 \phi = \frac{2 \pi d}{\lambda} \sin(\theta_{AOA})

其中，:math:`\theta_{AOA}` 是信号相对于阵列正前方的到达角，:math:`d` 是阵元间距（单位为米），:math:`\lambda` 是信号的波长。
将 :math:`\lambda = c/f` 代入上式，并求出 :math:`\theta_{AOA}`，我们就得到了

.. math::

 \theta_{AOA} = \sin^{-1}\left(\frac{c \phi}{2 \pi f d}\right)

这里的 :math:`c` 是光速，:math:`f` 是 HB100 的发射频率。注意公式中的 :math:`\phi` 以弧度为单位。
在下面的代码中，计算 :code:`steer_angle` 时就用到了这个公式。

.. code-block:: python

 powers = [] # 保存各个方向上的接收功率，用来估计信号的到达方向
 angle_of_arrivals = []
 for phase in np.arange(-180, 180, 2): # 扫描相邻阵元之间的相位差
     print(phase)
     # 设置相邻通道之间的相位差
     for i in range(8):
         # Analog Devices 的示例会将相位设为 phase_step_size（2.8125°）的整数倍，不过看起来没必要这么做
         channel_phase = (phase * i + phase_cal[i]) % 360.0
         phaser.elements.get(i + 1).rx_phase = channel_phase
     phaser.latch_rx_settings() # 使上面的设置生效

     # arcsin 的参数必须在 -1 和 1 之间，否则 NumPy 会给出警告
     steer_angle = np.degrees(np.arcsin(max(min(1, (3e8 * np.radians(phase)) / (2 * np.pi * signal_freq * phaser.element_spacing)), -1)))
     # 如果你正对着 Phaser 上有 32 个小方块的那一面，请把 steer_angle 乘以 -1
     angle_of_arrivals.append(steer_angle)
     data = phaser.sdr.rx() # 接收一批采样点
     data_sum = data[0] + data[1] # 将两个子阵列的信号相加（每个子阵列内部的 4 路信号已经相加了）
     power_dB = 10*np.log10(np.sum(np.abs(data_sum)**2))
     powers.append(power_dB)
     # 除了直接计算信号功率，你也可以先做 FFT，再取其中最大的那个频点的值，这样可以滤除一部分噪声
     # 我在测试时发现两种方法得到的结果几乎完全一样
     #PSD = 10*np.log10(np.abs(np.fft.fft(data_sum * np.blackman(len(data_sum))))**2) # 单位为 dB

 powers -= np.max(powers) # 归一化，使最大值为 0 dB

 plt.plot(angle_of_arrivals, powers, '.-')
 plt.xlabel("到达角（度）")
 plt.ylabel("归一化接收功率 [dB]")
 plt.show()

每次改变相邻阵元之间的相位差 :code:`phase` 时，我们都要重新设置这 8 个移相器。
对于第 :math:`i` 个阵元，我们把 :code:`phase` 乘以 :math:`i` （从 0 开始计数），加上这个阵元的相位校准值，再对 360° 取模，这样得到的相移就落在 0° 到 360° 之间了。
接着调用一次 :code:`rx()` 接收一批采样点，把两个通道的信号相加，计算总信号的功率。
把接收功率随到达角的变化画出来，结果应该和下图类似。

.. image:: images/phaser_sweep_zh.svg
   :scale: 100 %
   :align: center
   :alt: 使用 Phaser 扫描一次得到的接收功率随到达角的变化。

在这个例子中，我手里的 HB100 稍微偏离了 Phaser 的正前方。

如果你想把结果画在极坐标系中，也可以使用下面这段代码。

.. code-block:: python

 # 绘制极坐标图
 fig, ax = plt.subplots(subplot_kw={'projection': 'polar'})
 ax.plot(np.deg2rad(angle_of_arrivals), powers) # 角度以弧度为单位
 ax.set_rticks([-40, -30, -20, -10, 0])  # 少显示几个径向刻度
 ax.set_thetamin(np.min(angle_of_arrivals)) # 单位为度
 ax.set_thetamax(np.max(angle_of_arrivals))
 ax.set_theta_direction(-1) # 顺时针方向为正
 ax.set_theta_zero_location('N') # 让 0° 指向正上方
 ax.grid(True)
 plt.show()

.. image:: ../_images/phaser_sweep_polar.png
   :scale: 100 %
   :align: center
   :alt: 在极坐标系中绘制 Phaser 扫描一次的结果。

找出接收功率最大时所对应的角度，我们就可以估计出信号的到达方向了！

实时波束成形和空间加窗
#####################################

还记得我们在 :ref:`doa-chapter` 章节中学过的空间加窗（Spatial Tapering）吗？
到目前为止，我们一直将各个通道的增益设为相同的值，也就是说，8 路信号相加时的权重都是一样的。
就像做 FFT 之前可以先给时域信号加个窗一样，我们也可以给这 8 个通道分别乘以不同的权重，相当于在空间域中加了个窗。
甚至连用到的窗函数都是一样的，比如汉宁（Hanning）窗、汉明（Hamming）窗等。

为了让这个例子更有意思一些，我们再稍微修改一下前面的代码，实时显示扫描的结果。

.. code-block:: python

 plt.ion() # 为了能实时显示，需要启用交互模式
 print("开始扫描，按 Ctrl+C 停止")
 try:
     while True:
         powers = [] # 保存各个方向上的接收功率
         angle_of_arrivals = []
         for phase in np.arange(-180, 180, 6): # 扫描相邻阵元之间的相位差
             # 设置相邻通道之间的相位差
             for i in range(8):
                 # Analog Devices 的示例会将相位设为 phase_step_size（2.8125°）的整数倍，这里我们省略了这一步
                 channel_phase = (phase * i + phase_cal[i]) % 360.0
                 phaser.elements.get(i + 1).rx_phase = channel_phase

             # 通过设置各个通道的增益来加窗，别忘了增益校准值 gain_cal。下面的窗函数都可以试一试！
             gain_list = [127] * 8 # 矩形窗                    [127, 127, 127, 127, 127, 127, 127, 127]
             #gain_list = np.rint(np.hamming(8) * 127)         # [ 10,  32,  82, 121, 121,  82,  32,  10]
             #gain_list = np.rint(np.hanning(10)[1:-1] * 127)  # [ 15,  52,  95, 123, 123,  95,  52,  15]
             #gain_list = np.rint(np.blackman(10)[1:-1] * 127) # [  6,  33,  80, 121, 121,  80,  33,   6]
             #gain_list = np.rint(np.bartlett(10)[1:-1] * 127) # [ 28,  56,  85, 113, 113,  85,  56,  28]
             for i in range(8):
                 channel_gain = int(gain_list[i] * gain_cal[i])
                 phaser.elements.get(i + 1).rx_gain = channel_gain

             phaser.latch_rx_settings() # 使上面的设置生效

             # arcsin 的参数必须在 -1 和 1 之间，否则 NumPy 会给出警告
             steer_angle = np.degrees(np.arcsin(max(min(1, (3e8 * np.radians(phase)) / (2 * np.pi * signal_freq * phaser.element_spacing)), -1)))
             angle_of_arrivals.append(steer_angle)
             data = phaser.sdr.rx() # 接收一批采样点
             data_sum = data[0] + data[1] # 将两个子阵列的信号相加（每个子阵列内部的 4 路信号已经相加了）
             power_dB = 10*np.log10(np.sum(np.abs(data_sum)**2))
             powers.append(power_dB)

         powers -= np.max(powers) # 归一化，使最大值为 0 dB

         # 实时显示扫描结果
         plt.plot(angle_of_arrivals, powers, '.-')
         plt.xlabel("到达角（度）")
         plt.ylabel("归一化接收功率 [dB]")
         plt.draw()
         plt.pause(0.001)
         plt.clf()

 except KeyboardInterrupt:
     sys.exit() # 退出 Python

这时你应该能看到上一个例子中的曲线在实时更新了。
试着切换一下上面几行定义 :code:`gain_list` 的代码，看看使用不同的窗函数时有什么区别。
下面是使用矩形窗（也就相当于没有加窗）时的结果。

.. image:: images/phaser_animation_rect_zh.gif
   :scale: 100 %
   :align: center
   :alt: 在 Phaser 上使用矩形窗进行波束成形，实时显示扫描结果。

下面是使用汉明窗时的结果。

.. image:: images/phaser_animation_hamming_zh.gif
   :scale: 100 %
   :align: center
   :alt: 在 Phaser 上使用汉明窗进行波束成形，实时显示扫描结果。

注意到使用汉明窗时，旁瓣几乎都看不到了吗？
实际上，上面这几种窗函数中，除了矩形窗以外，其他窗函数都能大幅降低旁瓣，代价是主瓣会稍微变宽一些。

************************
单脉冲跟踪
************************

到目前为止，每次想知道 HB100 的信号是从哪个方向传来的，我们都得扫描一遍。
假设现在我们希望连续接收一个通信或雷达信号，而发射机又在移动，导致信号的到达角也在不断变化，该怎么办呢？

我们把持续估计这个信号的到达角的过程称为跟踪（Tracking）。
这里假设我们已经大致知道了信号的到达角（比如通过刚才的扫描找到了我们感兴趣的信号）。
本节中，我们将使用单脉冲跟踪（Monopulse Tracking）来自适应地调整各个阵元的权重，使主瓣始终指向信号传来的方向。
当然，除了单脉冲跟踪以外，还有其他很多跟踪方法。

单脉冲跟踪是由美国海军研究实验室（NRL）的 Robert Page 在 1943 年发明的。
它的基本思想很简单，如下图所示，我们在当前估计的到达角的两侧各形成一个波束，两个波束都稍微偏离这个角度。

.. image:: images/monopulse_zh.svg
   :align: center
   :target: ../_images/monopulse_zh.svg
   :alt: 两个波束分别指向估计的到达角的两侧，它们相加得到的和波束指向中间。

接着我们在数字域对这两个波束分别做加法和减法，得到和波束（Sum Beam）和差波束（Delta Beam）。
这就需要用到 Phaser 的两个数字通道，所以这里用到的实际上是一个混合阵列（当然，如果你自己设计硬件，也完全可以在模拟域完成加减法）。
如上图所示，和波束正好指向我们当前估计的到达方向，所以可以用它来解调和解码我们感兴趣的信号。
差波束的形状可能不太容易想象，不过它有一个很重要的特点，就是在和波束正对着的方向上恰好有一个零陷。
我们可以利用差波束与和波束的比值来跟踪信号，下面我们把这个比值的实部取平均，称为误差（Error）。

看一小段 Python 代码可能更容易理解。
还记得每次调用 :code:`rx()` 时，两个通道都会各自返回一批采样点吗？
下面的 :code:`data[0]` 对应 Pluto 的第一个接收通道（Phaser 的前 4 个阵元），:code:`data[1]` 对应第二个接收通道（后 4 个阵元）。
只要分别调整这两个子阵列的波束指向，我们就能得到上面所说的两个波束。接下来就可以计算和波束、差波束以及误差了。

.. code-block:: python

   data = phaser.sdr.rx()
   sum_beam = data[0] + data[1]
   delta_beam = data[0] - data[1]
   error = np.mean(np.real(delta_beam / sum_beam))

根据误差的正负，我们可以判断信号实际是从当前估计方向的哪一侧传来的，而误差的绝对值则告诉我们偏了多少。
这样一来，我们就可以根据误差更新对到达角的估计，并相应地调整权重。实时重复这一过程，就可以跟踪信号了。

为什么这样就能判断出信号是从哪一侧传来的呢？
回忆一下，将一个信号的相位偏移 180°，就相当于将它乘以 -1。
因此，要得到差波束，我们其实就是把第二个波束的相位偏移 180°，再和第一个波束相加。
如果信号主要是由第二个波束接收到的，那么差波束中的这个信号相对于和波束中的同一个信号，就会有大约 180° 的相位差。

再回忆一下，两个复数相除，得到的复数的幅度等于两者幅度之比，相位则等于两者的相位之差。
这样一来，如果信号主要落在第二个波束里，误差就是负的。第二个波束接收到的信号相对于第一个波束越强，误差的绝对值也就越大。

接下来我们就用 Python 来试一试。
先把前面用来扫描一次的代码复制过来，我们只需要在扫描结束之后找出接收功率最大时所对应的相位差。

（译者注：原文中没有定义下面用到的 :code:`phase_angles`。如果你用的是前面步长为 2° 的例子，在扫描前加上一行 :code:`phase_angles = np.arange(-180, 180, 2)` 即可。这里要用的是相邻阵元间的相位差，:code:`angle_of_arrivals` 里保存的则是换算后的到达角。）

.. code-block:: python

   # 使用前面的代码扫描一次相位差，得到信号到达角的初步估计
   # ...
   current_phase = phase_angles[np.argmax(powers)]
   print("接收功率最大时的相位差为", current_phase)

接下来我们将刚才得到的相位差分别减去和加上一个小的偏移量，从而形成两个波束。
请注意，这里调整的仍然是相邻阵元之间的相位差，我们还没有把它换算成波束指向的角度。
下面的代码基本上就是把前面设置移相器的代码写了两遍，只不过现在我们用前 4 个阵元形成第一个波束，用后 4 个阵元形成第二个波束。

（译者注：原文中说的是向两侧各偏移 5°，但下面的 :code:`np.radians(5)` 已经把 5° 换算成了弧度，而 :code:`current_phase` 的单位仍然是度。这样一来，实际加减的只有约 0.087°。要偏移 5°，这里和后面完整示例中的 :code:`phase_offset` 都应直接设为 :code:`5`。）

.. code-block:: python

   # 在当前估计的方向两侧各形成一个波束
   phase_offset = np.radians(5) # 试着改改这里的 5，看看相位差偏移量对结果有什么影响
   phase_lower = current_phase - phase_offset
   phase_upper = current_phase + phase_offset
   # 用前 4 个阵元形成第一个波束
   for i in range(0, 4):
      channel_phase = (phase_lower * i + phase_cal[i]) % 360.0
      phaser.elements.get(i + 1).rx_phase = channel_phase
   # 用后 4 个阵元形成第二个波束
   for i in range(4, 8):
      channel_phase = (phase_upper * i + phase_cal[i]) % 360.0
      phaser.elements.get(i + 1).rx_phase = channel_phase
   phaser.latch_rx_settings() # 使上面的设置生效

先让这两个波束的权重保持不变，看看前面所说的误差到底是什么样子的。
等程序完成初始化、找到初始到达角之后，试着将 HB100 稍微向左、向右移动一下。

.. code-block:: python

   print("现在请稍微左右移动一下 HB100")
   error_log = []
   for i in range(1000):
      data = phaser.sdr.rx() # 接收一批采样点
      sum_beam = data[0] + data[1]
      delta_beam = data[0] - data[1]
      error = np.mean(np.real(delta_beam / sum_beam))
      error_log.append(error)
      print(error)
      time.sleep(0.01)

   plt.plot(error_log)
   plt.plot([0,len(error_log)], [0,0], 'r--')
   plt.xlabel("迭代次数")
   plt.ylabel("误差")
   plt.show()

.. image:: images/monopulse_waving_zh.svg
   :align: center
   :target: ../_images/monopulse_waving_zh.svg
   :alt: 保持两个波束的权重不变，左右移动 HB100 时误差随时间的变化。

在这个例子中，最开始扫描时，我一直拿着 HB100 保持不动。
等扫描结束后，我把它往右移了一点，来回晃了晃，然后又把它移到初始位置的左侧，来回晃了晃。
在图中横坐标为 400 左右的地方，我又把它移回了右侧，停了一会儿，最后又晃了几下。

从图中可以看出，HB100 偏离初始方向越远，误差的绝对值就越大。根据误差的正负，我们还可以判断出 HB100 位于初始方向的哪一侧。

现在我们来根据误差更新权重。
我们把刚才的 for 循环去掉，用一个新的 for 循环把设置移相器、接收采样点、计算误差以及更新相位差这几个步骤都包含进来。
为了方便大家理解，除了最开始扫描的那部分以外，下面给出了完整的代码。

.. code-block:: python

   # 扫描一次相位差，得到信号到达角的初步估计
   # ...
   current_phase = phase_angles[np.argmax(powers)]
   print("接收功率最大时的相位差为", current_phase)

   # 这次我们要根据误差更新 current_phase 了
   print("现在请稍微左右移动一下 HB100")
   phase_log = []
   error_log = []
   for ii in range(500):
      # 根据给定的偏移量，在当前估计的方向两侧各形成一个波束
      phase_offset = np.radians(5)
      phase_lower = current_phase - phase_offset
      phase_upper = current_phase + phase_offset
      # 用前 4 个阵元形成第一个波束
      for i in range(0, 4):
            channel_phase = (phase_lower * i + phase_cal[i]) % 360.0
            phaser.elements.get(i + 1).rx_phase = channel_phase
      # 用后 4 个阵元形成第二个波束
      for i in range(4, 8):
            channel_phase = (phase_upper * i + phase_cal[i]) % 360.0
            phaser.elements.get(i + 1).rx_phase = channel_phase
      phaser.latch_rx_settings() # 使上面的设置生效

      data = phaser.sdr.rx() # 接收一批采样点
      sum_beam = data[0] + data[1]
      delta_beam = data[0] - data[1]
      error = np.mean(np.real(delta_beam / sum_beam))
      error_log.append(error)
      print(error)

      # 根据误差更新对到达角的估计
      current_phase += -10 * error # 这里的 -10 是我反复尝试之后选的，这样跟踪的速度比较合适
      steer_angle = np.degrees(np.arcsin(max(min(1, (3e8 * np.radians(current_phase)) / (2 * np.pi * signal_freq * phaser.element_spacing)), -1)))
      phase_log.append(steer_angle) # 直接把波束指向的角度画出来，比画相位差更直观

      time.sleep(0.01)

   fig, [ax0, ax1] = plt.subplots(2, 1, figsize=(8, 10))

   ax0.plot(phase_log)
   ax0.plot([0,len(phase_log)], [0,0], 'r--')
   ax0.set_xlabel("迭代次数")
   ax0.set_ylabel("估计的到达角（度）")

   ax1.plot(error_log)
   ax1.plot([0,len(error_log)], [0,0], 'r--')
   ax1.set_xlabel("迭代次数")
   ax1.set_ylabel("误差")

   plt.show()

.. image:: images/monopulse_tracking_zh.svg
   :align: center
   :target: ../_images/monopulse_tracking_zh.svg
   :alt: 在 Phaser 前面来回移动 HB100 时，单脉冲跟踪得到的到达角估计值和误差随时间的变化。

比较一下上面两幅图，你会发现，误差反映了我们估计的相位差变化得有多快。
回头看一下更新 :code:`current_phase` 的那行代码，每次迭代时相位差的变化量正好是误差的 -10 倍。
由于我们成功地跟踪到了信号，将这个相位差换算成波束指向的角度之后，就和信号实际的到达角相当接近了。

（译者注：英文原版插图中，上半部分的纵坐标标为 “Phase Estimate”，但从代码中可以看到，存入 :code:`phase_log` 并画出来的是 :code:`steer_angle`，也就是估计的到达角。）

有一点光看这两幅图可能看不太出来，如果你突然移动一下 HB100，系统需要一点时间才能调整过来，通常不到一秒钟就能跟上。
如果信号的到达角变化得太快，在我们来得及调整波束之前，信号就已经跑到两个波束的主瓣以外了。这也正是我们需要避免的情况。

使用一维阵列来演示单脉冲跟踪的好处是，整个过程比较容易想象。
不过，实际应用中的单脉冲跟踪几乎都是二维的，用到的是二维阵列（也叫平面阵列），而 Phaser 用的是线阵。
在二维的情况下，我们需要形成 4 个波束。经过处理后，得到一个和波束和 4 个差波束，用来在两个维度上调整波束的指向。

************************
使用 Phaser 实现雷达
************************

敬请期待！

************************
小结
************************

绘制本章中各幅图所用的全部代码都可以在本书的 GitHub 页面上找到。
