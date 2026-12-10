from decimal import Decimal
from evo.core.trajectory import PoseTrajectory3D
import hashlib
import numpy as np
import os
from pathlib import Path
from robotdataprocess import NoDataNearTimeException, SequentialDataLookupParams
from robotdataprocess.data_types.Data import CoordinateFrame
from robotdataprocess.data_types.OdometryData import OdometryData
from robotdataprocess.data_types.PathData import PathData
import tempfile
from typeguard import TypeCheckError
from typing import List
import unittest
import unittest.mock

# Robotdatapy-generated goldens (robotdatapy 1.0.3, numpy 1.24.4, scipy 1.13.1): (t, interp, method, expected)
TIMES = [0.0, 0.25, 0.5, 1.0, 2.0]
BIG_TIMES = [1700000000.1, 1700000000.35, 1700000000.72, 1700000001.3]
POS = [[1.1, -2.3, 0.7], [1.9, -2.0, 0.3], [3.3, -1.1, -0.2], [2.7, 0.4, -1.3], [0.1, 1.7, 2.9]]
QUAT = [[0.1, 0.2, 0.3, 0.9], [0.0, 0.0, 0.38268343236508984, 0.9238795325112867],
        [-0.3, 0.1, 0.5, 0.7], [0.5, 0.5, 0.5, 0.5], [0.0, 0.0, 0.0, 2.0]]
T_POST = np.array([[0.0, 0.0, 1.0, 0.1], [-1.0, 0.0, 0.0, -0.05], [0.0, -1.0, 0.0, 0.2], [0.0, 0.0, 0.0, 1.0]])
POSTMULTIPLIED_GOLDEN = {
    0.3: [[0.7652584695154542, 0.01619127059664488, 0.6435194772431765, 2.2793766170807612],
          [-0.6354621917700047, -0.14064003404090364, 0.7592155054105755, -1.747723552239262],
          [0.10279726487473596, -0.9899283931585355, -0.09733703690185809, 0.39339183818525814], [0.0, 0.0, 0.0, 1.0]],
    0.5: [[0.9047619047619049, 0.1904761904761905, 0.38095238095238093, 3.345238095238095],
          [-0.19047619047619047, -0.6190476190476192, 0.7619047619047621, -0.9095238095238096],
          [0.38095238095238104, -0.761904761904762, -0.523809523809524, -0.08095238095238096], [0.0, 0.0, 0.0, 1.0]],
}
RANDOM_HASH_GOLDEN = {True: ('5d31fa79ae296fadf6219665a8af1fddb24027241c10bf2e9fe73504bbad2fc8', 137),
                      False: ('2f30198891ffc8bbf9f8275d11dc1c14b6f1b7240f92ac0fe34540097127f7da', 0)}
RANDOM_INTERP_GOLDEN_PATH = Path(__file__).parent / 'files' / 'test_PathData_lookup' / 'random_trajectory_interp_golden.npz'
RANDOM_INTERP_ROTATION_ATOL = 1e-12  # scipy's Slerp/Rotation output varies by ~1e-16 across versions
CSV_ROWS_GOLDEN = (b'#timestamp_kf,x,y,z,qx,qy,qz,qw\r\n0,1.1,-2.3,0.7,0.9,0.1,0.2,0.3\r\n'
                   b'249999999,1.9,-2.0,0.3,0.9238795325112867,0.0,0.0,0.38268343236508984\r\n'
                   b'499999999,3.3,-1.1,-0.2,0.7,-0.3,0.1,0.5\r\n999999999,2.7,0.4,-1.3,0.5,0.5,0.5,0.5\r\n'
                   b'1999999999,0.1,1.7,2.9,2.0,0.0,0.0,0.0\r\n')
CSV_DUPLICATE_GOLDEN = (b'#timestamp_kf,x,y,z,qx,qy,qz,qw\r\n0,1.1,-2.3,0.7,0.9,0.1,0.2,0.3\r\n'
                        b'999999999,1.9,-2.0,0.3,0.9238795325112867,0.0,0.0,0.38268343236508984\r\n'
                        b'999999999,1.9,-2.0,0.3,0.9238795325112867,0.0,0.0,0.38268343236508984\r\n'
                        b'1999999999,2.7,0.4,-1.3,0.5,0.5,0.5,0.5\r\n')
CSV_BIG_TIMES_GOLDEN = (b'#timestamp_kf,x,y,z,qx,qy,qz,qw\r\n1700000000123456512,1.1,-2.3,0.7,0.9,0.1,0.2,0.3\r\n'
                        b'1700000000500000000,1.9,-2.0,0.3,0.9238795325112867,0.0,0.0,0.38268343236508984\r\n'
                        b'1700000001000000000,3.3,-1.1,-0.2,0.7,-0.3,0.1,0.5\r\n')
FROM_POSES_POSITIONS_GOLDEN = [[1.1, -2.3, 0.7], [2.1799999999999997, -1.82, 0.2],
                               [3.1799999999999997, -0.8000000000000002, -0.42], [1.42, -2.1799999999999997, 0.5399999999999999]]
FROM_POSES_ORIENTATIONS_GOLDEN = [
    [0.10259783520851541, 0.20519567041703082, 0.30779350562554625, 0.9233805168766387],
    [-0.06732178754800783, 0.022440595849335946, 0.4215882837987064, 0.9040063691937845],
    [-0.16101687555985608, 0.2107337794180069, 0.5824844343958699, 0.7683597618848012],
    [0.061945225106355445, 0.12389045021271088, 0.3401712841753415, 0.9301061460151276]]
POSE_CASES = [
    (0.5, True, 'pose', [[0.38095238095238093, -0.9047619047619049, -0.1904761904761905, 3.3], [0.7619047619047621, 0.19047619047619047, 0.6190476190476192, -1.1], [-0.523809523809524, -0.38095238095238104, 0.761904761904762, -0.2], [0.0, 0.0, 0.0, 1.0]]),
    (0.5, True, 'position', [3.3, -1.1, -0.2]),
    (0.5, True, 'orientation', [-0.3, 0.1, 0.5, 0.7]),
    (0.3, True, 'pose', [[0.6435194772431765, -0.7652584695154542, -0.01619127059664488, 2.1799999999999997], [0.7592155054105755, 0.6354621917700047, 0.14064003404090364, -1.82], [-0.09733703690185809, -0.10279726487473596, 0.9899283931585355, 0.2], [0.0, 0.0, 0.0, 1.0]]),
    (0.3, True, 'position', [2.1799999999999997, -1.82, 0.2]),
    (0.3, True, 'orientation', [-0.06732178754800783, 0.022440595849335946, 0.4215882837987064, 0.9040063691937846]),
    (0.6, True, 'pose', [[0.23260631579745306, -0.962978592101642, 0.13625906577206218, 3.1799999999999997], [0.8272518131544127, 0.26957089894293107, 0.4929360689540148, -0.8000000000000002], [-0.5114183605267538, -0.001939483704407885, 0.8593296799942894, -0.42], [0.0, 0.0, 0.0, 1.0]]),
    (0.6, True, 'position', [3.1799999999999997, -0.8000000000000002, -0.42]),
    (0.6, True, 'orientation', [-0.16101687555985605, 0.2107337794180069, 0.5824844343958698, 0.7683597618848013]),
    (0.75, True, 'pose', [[0.05264632204489206, -0.7868705111349573, 0.6148684115169332, 3.0], [0.9229736823033866, 0.2734084129663593, 0.2708642122808843, -0.3500000000000001], [-0.38124525774161805, 0.5532473573596424, 0.7406547205169893, -0.75], [0.0, 0.0, 0.0, 1.0]]),
    (0.75, True, 'position', [3.0, -0.3500000000000001, -0.75]),
    (0.75, True, 'orientation', [0.09821301920003205, 0.3464489033048301, 0.594684787409628, 0.7188027294620272]),
    (0.125, True, 'pose', [[0.7367350075225827, -0.6364862070373682, 0.22826922031208016, 1.5], [0.6578498956806107, 0.7527577740050145, -0.02427443980868417, -2.15], [-0.1563810840341954, 0.16805071236445362, 0.973295389195947, 0.5], [0.0, 0.0, 0.0, 1.0]]),
    (0.125, True, 'position', [1.5, -2.15, 0.5]),
    (0.125, True, 'orientation', [0.05167650414264996, 0.1033530082852999, 0.3477796025029178, 0.9304284188914729]),
    (0.1, True, 'pose', [[0.7378693075371818, -0.6174419605647791, 0.2726065118967662, 1.42], [0.6481396478725955, 0.7608925730180441, -0.03094332208358544, -2.1799999999999997], [-0.18831856480492803, 0.1995192162672617, 0.9616278908652296, 0.5399999999999999], [0.0, 0.0, 0.0, 1.0]]),
    (0.1, True, 'position', [1.42, -2.1799999999999997, 0.5399999999999999]),
    (0.1, True, 'orientation', [0.061945225106355445, 0.12389045021271088, 0.3401712841753415, 0.9301061460151276]),
    (1.45, True, 'pose', [[0.6044910953838669, -0.32968126357884886, 0.7251901681949822, 1.5300000000000002], [0.7251901681949822, 0.6044910953838669, -0.32968126357884886, 0.9849999999999999], [-0.32968126357884886, 0.7251901681949822, 0.6044910953838669, 0.5899999999999999], [0.0, 0.0, 0.0, 1.0]]),
    (1.45, True, 'position', [1.5300000000000002, 0.9849999999999999, 0.5899999999999999]),
    (1.45, True, 'orientation', [0.31444749347710393, 0.31444749347710393, 0.31444749347710393, 0.838670567945424]),
    (0.0, True, 'pose', [[0.7263157894736842, -0.5263157894736842, 0.4421052631578947, 1.1], [0.6105263157894737, 0.7894736842105263, -0.06315789473684214, -2.3], [-0.31578947368421056, 0.3157894736842105, 0.8947368421052632, 0.7], [0.0, 0.0, 0.0, 1.0]]),
    (0.0, True, 'position', [1.1, -2.3, 0.7]),
    (0.0, True, 'orientation', [0.1, 0.2, 0.3, 0.9]),
    (-0.05, True, 'pose', [[0.7263157894736842, -0.5263157894736842, 0.4421052631578947, 1.1], [0.6105263157894737, 0.7894736842105263, -0.06315789473684214, -2.3], [-0.31578947368421056, 0.3157894736842105, 0.8947368421052632, 0.7], [0.0, 0.0, 0.0, 1.0]]),
    (-0.05, True, 'position', [1.1, -2.3, 0.7]),
    (-0.05, True, 'orientation', [0.1, 0.2, 0.3, 0.9]),
    (2.08, True, 'pose', [[1.0, 0.0, 0.0, 0.1], [0.0, 1.0, 0.0, 1.7], [0.0, 0.0, 1.0, 2.9], [0.0, 0.0, 0.0, 1.0]]),
    (2.08, True, 'position', [0.1, 1.7, 2.9]),
    (2.08, True, 'orientation', [0.0, 0.0, 0.0, 2.0]),
    (2.0, True, 'pose', [[1.0, 0.0, 0.0, 0.1], [0.0, 1.0, 0.0, 1.7], [0.0, 0.0, 1.0, 2.9], [0.0, 0.0, 0.0, 1.0]]),
    (2.0, True, 'position', [0.1, 1.7, 2.9]),
    (2.0, True, 'orientation', [0.0, 0.0, 0.0, 2.0]),
    (1.37, True, 'pose', 'Desired time: 1.37. Closest time: [1.0, 2.0]'),
    (1.37, True, 'position', 'Desired time: 1.37. Closest time: [1.0, 2.0]'),
    (1.37, True, 'orientation', 'Desired time: 1.37. Closest time: [1.0, 2.0]'),
    (-0.7, True, 'pose', 'Desired time: -0.7. Closest time: [0.0, 0.0]'),
    (-0.7, True, 'position', 'Desired time: -0.7. Closest time: [0.0, 0.0]'),
    (-0.7, True, 'orientation', 'Desired time: -0.7. Closest time: [0.0, 0.0]'),
    (0.5, False, 'pose', [[0.38095238095238093, -0.9047619047619049, -0.1904761904761905, 3.3], [0.7619047619047621, 0.19047619047619047, 0.6190476190476192, -1.1], [-0.523809523809524, -0.38095238095238104, 0.761904761904762, -0.2], [0.0, 0.0, 0.0, 1.0]]),
    (0.5, False, 'position', [3.3, -1.1, -0.2]),
    (0.5, False, 'orientation', [-0.3, 0.1, 0.5, 0.7]),
    (0.3, False, 'pose', [[0.7071067811865475, -0.7071067811865477, 0.0, 1.9], [0.7071067811865477, 0.7071067811865475, 0.0, -2.0], [0.0, 0.0, 1.0, 0.3], [0.0, 0.0, 0.0, 1.0]]),
    (0.3, False, 'position', [1.9, -2.0, 0.3]),
    (0.3, False, 'orientation', [0.0, 0.0, 0.38268343236508984, 0.9238795325112867]),
    (0.6, False, 'pose', [[0.38095238095238093, -0.9047619047619049, -0.1904761904761905, 3.3], [0.7619047619047621, 0.19047619047619047, 0.6190476190476192, -1.1], [-0.523809523809524, -0.38095238095238104, 0.761904761904762, -0.2], [0.0, 0.0, 0.0, 1.0]]),
    (0.6, False, 'position', [3.3, -1.1, -0.2]),
    (0.6, False, 'orientation', [-0.3, 0.1, 0.5, 0.7]),
    (0.75, False, 'pose', [[0.0, 0.0, 1.0, 2.7], [1.0, 0.0, 0.0, 0.4], [0.0, 1.0, 0.0, -1.3], [0.0, 0.0, 0.0, 1.0]]),
    (0.75, False, 'position', [2.7, 0.4, -1.3]),
    (0.75, False, 'orientation', [0.5, 0.5, 0.5, 0.5]),
    (0.125, False, 'pose', [[0.7071067811865475, -0.7071067811865477, 0.0, 1.9], [0.7071067811865477, 0.7071067811865475, 0.0, -2.0], [0.0, 0.0, 1.0, 0.3], [0.0, 0.0, 0.0, 1.0]]),
    (0.125, False, 'position', [1.9, -2.0, 0.3]),
    (0.125, False, 'orientation', [0.0, 0.0, 0.38268343236508984, 0.9238795325112867]),
    (0.1, False, 'pose', [[0.7263157894736842, -0.5263157894736842, 0.4421052631578947, 1.1], [0.6105263157894737, 0.7894736842105263, -0.06315789473684214, -2.3], [-0.31578947368421056, 0.3157894736842105, 0.8947368421052632, 0.7], [0.0, 0.0, 0.0, 1.0]]),
    (0.1, False, 'position', [1.1, -2.3, 0.7]),
    (0.1, False, 'orientation', [0.1, 0.2, 0.3, 0.9]),
    (1.45, False, 'pose', [[0.0, 0.0, 1.0, 2.7], [1.0, 0.0, 0.0, 0.4], [0.0, 1.0, 0.0, -1.3], [0.0, 0.0, 0.0, 1.0]]),
    (1.45, False, 'position', [2.7, 0.4, -1.3]),
    (1.45, False, 'orientation', [0.5, 0.5, 0.5, 0.5]),
    (0.0, False, 'pose', [[0.7263157894736842, -0.5263157894736842, 0.4421052631578947, 1.1], [0.6105263157894737, 0.7894736842105263, -0.06315789473684214, -2.3], [-0.31578947368421056, 0.3157894736842105, 0.8947368421052632, 0.7], [0.0, 0.0, 0.0, 1.0]]),
    (0.0, False, 'position', [1.1, -2.3, 0.7]),
    (0.0, False, 'orientation', [0.1, 0.2, 0.3, 0.9]),
    (-0.05, False, 'pose', [[0.7263157894736842, -0.5263157894736842, 0.4421052631578947, 1.1], [0.6105263157894737, 0.7894736842105263, -0.06315789473684214, -2.3], [-0.31578947368421056, 0.3157894736842105, 0.8947368421052632, 0.7], [0.0, 0.0, 0.0, 1.0]]),
    (-0.05, False, 'position', [1.1, -2.3, 0.7]),
    (-0.05, False, 'orientation', [0.1, 0.2, 0.3, 0.9]),
    (2.08, False, 'pose', [[1.0, 0.0, 0.0, 0.1], [0.0, 1.0, 0.0, 1.7], [0.0, 0.0, 1.0, 2.9], [0.0, 0.0, 0.0, 1.0]]),
    (2.08, False, 'position', [0.1, 1.7, 2.9]),
    (2.08, False, 'orientation', [0.0, 0.0, 0.0, 2.0]),
    (2.0, False, 'pose', [[1.0, 0.0, 0.0, 0.1], [0.0, 1.0, 0.0, 1.7], [0.0, 0.0, 1.0, 2.9], [0.0, 0.0, 0.0, 1.0]]),
    (2.0, False, 'position', [0.1, 1.7, 2.9]),
    (2.0, False, 'orientation', [0.0, 0.0, 0.0, 2.0]),
    (1.37, False, 'pose', [[0.0, 0.0, 1.0, 2.7], [1.0, 0.0, 0.0, 0.4], [0.0, 1.0, 0.0, -1.3], [0.0, 0.0, 0.0, 1.0]]),
    (1.37, False, 'position', [2.7, 0.4, -1.3]),
    (1.37, False, 'orientation', [0.5, 0.5, 0.5, 0.5]),
    (-0.7, False, 'pose', 'Desired time: -0.7. Closest time: 0.0'),
    (-0.7, False, 'position', 'Desired time: -0.7. Closest time: 0.0'),
    (-0.7, False, 'orientation', 'Desired time: -0.7. Closest time: 0.0'),
]
BIG_TIME_POSE_CASES = [
    (1700000000.2, True, 'pose', [[0.737869305658087, -0.6174420740009049, 0.272606260054889, 1.4200004577636718], [0.6481397031693416, 0.7608925275344144, -0.03094328227335162, -2.179999828338623], [-0.1883183818516147, 0.19951903867990028, 0.9616279635394542, 0.539999771118164], [0.0, 0.0, 0.0, 1.0]]),
    (1700000000.2, True, 'position', [1.4200004577636718, -2.179999828338623, 0.539999771118164]),
    (1700000000.2, True, 'orientation', [0.06194516644625776, 0.12389033289251551, 0.3401713282843489, 0.9301061494168227]),
    (1700000000.9, True, 'pose', [[0.15759432775403104, -0.9338798767995216, 0.320986609640754, 3.1137930098951943], [0.8641973219281509, 0.2877120139402628, 0.4127769201477358, -0.6344825247379863], [-0.47783576324085175, 0.21234446718327457, 0.852398269956412, -0.5413794818588102], [0.0, 0.0, 0.0, 1.0]]),
    (1700000000.9, True, 'position', [3.1137930098951943, -0.6344825247379863, -0.5413794818588102]),
    (1700000000.9, True, 'orientation', [-0.06611362162473855, 0.26349545358023724, 0.5931045287852129, 0.7579090663877008]),
    (1700000001.0, True, 'pose', [[0.06061103519636496, -0.8049317357286155, 0.5902636726322766, 3.0103448190813813], [0.9180527345264554, 0.27707158106275537, 0.2835674797925228, -0.37586204770345333], [-0.39179775272571804, 0.5247058602534408, 0.7557633764444887, -0.731034498350801], [0.0, 0.0, 0.0, 1.0]]),
    (1700000001.0, True, 'position', [3.0103448190813813, -0.37586204770345333, -0.731034498350801]),
    (1700000001.0, True, 'orientation', [0.08333078316132789, 0.33937338191949507, 0.5954159806776621, 0.7234372800567457]),
    (1700000000.72, True, 'pose', [[0.38095238095238093, -0.9047619047619049, -0.1904761904761905, 3.3], [0.7619047619047621, 0.19047619047619047, 0.6190476190476192, -1.1], [-0.523809523809524, -0.38095238095238104, 0.761904761904762, -0.2], [0.0, 0.0, 0.0, 1.0]]),
    (1700000000.72, True, 'position', [3.3, -1.1, -0.2]),
    (1700000000.72, True, 'orientation', [-0.3, 0.1, 0.5, 0.7]),
    (1700000000.2, False, 'pose', [[0.7263157894736842, -0.5263157894736842, 0.4421052631578947, 1.1], [0.6105263157894737, 0.7894736842105263, -0.06315789473684214, -2.3], [-0.31578947368421056, 0.3157894736842105, 0.8947368421052632, 0.7], [0.0, 0.0, 0.0, 1.0]]),
    (1700000000.2, False, 'position', [1.1, -2.3, 0.7]),
    (1700000000.2, False, 'orientation', [0.1, 0.2, 0.3, 0.9]),
    (1700000000.9, False, 'pose', [[0.38095238095238093, -0.9047619047619049, -0.1904761904761905, 3.3], [0.7619047619047621, 0.19047619047619047, 0.6190476190476192, -1.1], [-0.523809523809524, -0.38095238095238104, 0.761904761904762, -0.2], [0.0, 0.0, 0.0, 1.0]]),
    (1700000000.9, False, 'position', [3.3, -1.1, -0.2]),
    (1700000000.9, False, 'orientation', [-0.3, 0.1, 0.5, 0.7]),
    (1700000001.0, False, 'pose', [[0.38095238095238093, -0.9047619047619049, -0.1904761904761905, 3.3], [0.7619047619047621, 0.19047619047619047, 0.6190476190476192, -1.1], [-0.523809523809524, -0.38095238095238104, 0.761904761904762, -0.2], [0.0, 0.0, 0.0, 1.0]]),
    (1700000001.0, False, 'position', [3.3, -1.1, -0.2]),
    (1700000001.0, False, 'orientation', [-0.3, 0.1, 0.5, 0.7]),
    (1700000000.72, False, 'pose', [[0.38095238095238093, -0.9047619047619049, -0.1904761904761905, 3.3], [0.7619047619047621, 0.19047619047619047, 0.6190476190476192, -1.1], [-0.523809523809524, -0.38095238095238104, 0.761904761904762, -0.2], [0.0, 0.0, 0.0, 1.0]]),
    (1700000000.72, False, 'position', [3.3, -1.1, -0.2]),
    (1700000000.72, False, 'orientation', [-0.3, 0.1, 0.5, 0.7]),
]


def make_path(times: List[float], positions: list, orientations: list, interp: bool, time_tol: float) -> PathData:
    """ A PathData over float inputs (stored as Decimal(str(x))) with the given lookup params. """
    with unittest.mock.patch('builtins.print'):
        path = PathData('world', times, np.array(positions, dtype=np.float64),
                        np.array(orientations, dtype=np.float64), CoordinateFrame.FLU)
    path.set_lookup_params(SequentialDataLookupParams(interp=interp, time_tol=time_tol))
    return path


def golden_lookup(cases: list, t: float, interp: bool, method: str):
    """ The golden entry for (t, interp, method). """
    for case_t, case_interp, case_method, expected in cases:
        if case_t == t and case_interp == interp and case_method == method:
            return expected
    raise KeyError((t, interp, method))


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestPathDataLookup(unittest.TestCase):
    """ pose / T_WB / position / orientation bitwise equal to robotdatapy's PoseData. """

    def check_cases(self, times: List[float], time_tol: float, cases: list):
        """ Runs golden (t, interp, method, expected) cases; also checks T_WB equals pose. """
        for t, interp, method, expected in cases:
            with self.subTest(t=t, interp=interp, method=method):
                path = make_path(times, POS[:len(times)], QUAT[:len(times)], interp, time_tol)
                if isinstance(expected, str):
                    with self.assertRaises(NoDataNearTimeException) as ctx:
                        getattr(path, method)(t)
                    self.assertEqual(str(ctx.exception), expected)
                    continue
                out = getattr(path, method)(t)
                self.assertEqual(out.dtype, np.float64)
                np.testing.assert_array_equal(out, expected)
                if method == 'pose':
                    np.testing.assert_array_equal(path.T_WB(t), expected)

    def test_small_times_golden(self):
        """ Exact samples return the stored (unnormalized) quaternion; brackets slerp; ends clamp; gaps raise. """
        self.check_cases(TIMES, 0.6, POSE_CASES)

    def test_big_times_golden(self):
        """ Epoch-sized times, where np.interp and the stored-quaternion shortcut would both change bits. """
        self.check_cases(BIG_TIMES, 1.0, BIG_TIME_POSE_CASES)

    def test_raw_quaternion_returned_at_samples(self):
        """ The unnormalized [0, 0, 0, 2] sample comes back as is, both exactly and clamped past the end. """
        path = make_path(TIMES, POS, QUAT, True, 0.6)
        for t in (2.0, 2.08):
            np.testing.assert_array_equal(path.orientation(t), [0.0, 0.0, 0.0, 2.0])

    def test_returned_arrays_do_not_alias_data(self):
        """ Mutating a returned sample does not change later lookups. """
        path = make_path(TIMES, POS, QUAT, False, 0.6)
        path.position(0.5)[0] = 99.0
        path.orientation(0.5)[0] = 99.0
        np.testing.assert_array_equal(path.position(0.5), POS[2])
        np.testing.assert_array_equal(path.orientation(0.5), QUAT[2])

    def test_per_call_overrides(self):
        """ Keyword overrides switch interpolation and tolerance for one call only. """
        path = make_path(TIMES, POS, QUAT, False, 0.01)
        np.testing.assert_array_equal(path.pose(0.3, interp=True, time_tol=0.6),
                                      golden_lookup(POSE_CASES, 0.3, True, 'pose'))
        np.testing.assert_array_equal(path.T_WB(0.3, interp=True, time_tol=0.6),
                                      golden_lookup(POSE_CASES, 0.3, True, 'pose'))
        np.testing.assert_array_equal(path.position(0.3, interp=True, time_tol=0.6),
                                      golden_lookup(POSE_CASES, 0.3, True, 'position'))
        np.testing.assert_array_equal(path.orientation(0.3, time_tol=0.6),
                                      golden_lookup(POSE_CASES, 0.3, False, 'orientation'))
        with self.assertRaises(NoDataNearTimeException):
            path.pose(0.3)
        np.testing.assert_array_equal(path.position(0.3, causal=True, time_tol=0.6), POS[1])

    def test_postmultiply_at_call_site(self):
        """ pose(t) @ T matches robotdatapy's per-query T_postmultiply to within float rounding. """
        path = make_path(TIMES, POS, QUAT, True, 0.6)
        for t, expected in POSTMULTIPLIED_GOLDEN.items():
            np.testing.assert_allclose(path.pose(t) @ T_POST, expected, rtol=1e-12, atol=1e-12)

    def test_random_trajectory_hash(self):
        """
        1067 queries (incl. out-of-tolerance ones) over a 200-pose epoch-time trajectory hash to the golden. With
        interp=True the Slerp-derived orientation and T_WB are instead compared to a stored golden within
        RANDOM_INTERP_ROTATION_ATOL, as their last bits depend on the scipy version.
        """
        rng = np.random.default_rng(12345)
        n = 200
        times = np.cumsum(rng.uniform(0.01, 0.2, n)) + 1.7e9
        pos = rng.normal(size=(n, 3)) * 50
        quat = rng.normal(size=(n, 4))
        quat = quat / np.linalg.norm(quat, axis=1, keepdims=True)
        quat[::7] *= 1.0000001
        queries = np.concatenate([rng.uniform(times[0] - 0.05, times[-1] + 0.05, 1000), times[::3]])
        for interp, (golden_hash, golden_raises) in RANDOM_HASH_GOLDEN.items():
            with self.subTest(interp=interp):
                path = make_path(times, pos, quat, interp, 0.15)
                digest = hashlib.sha256()
                raises = 0
                T_WBs: List[np.ndarray] = []
                orientations: List[np.ndarray] = []
                for t in queries:
                    try:
                        T_WB: np.ndarray = path.T_WB(t)
                        if not interp:
                            digest.update(T_WB.tobytes())
                        digest.update(path.position(t).tobytes())
                        orientation: np.ndarray = path.orientation(t)
                        if not interp:
                            digest.update(orientation.tobytes())
                        digest.update(np.asarray(path.idx(t), dtype=np.int64).tobytes())
                        digest.update(np.float64(path.nearest_time(t)).tobytes())
                        T_WBs.append(T_WB)
                        orientations.append(orientation)
                    except NoDataNearTimeException:
                        raises += 1
                        digest.update(b"raise")
                self.assertEqual((digest.hexdigest(), raises), (golden_hash, golden_raises))

                # Interpolated rotations are checked within tolerance instead of by hash
                if interp:
                    golden = np.load(RANDOM_INTERP_GOLDEN_PATH)
                    np.testing.assert_allclose(np.array(T_WBs), golden['T_WB'], rtol=0, atol=RANDOM_INTERP_ROTATION_ATOL)
                    np.testing.assert_allclose(np.array(orientations), golden['orientation'], rtol=0,
                                               atol=RANDOM_INTERP_ROTATION_ATOL)

    def test_duplicate_times(self):
        """ An exact query on duplicated times: position is nan (0/0), orientation/pose raise Slerp's ValueError. """
        path = make_path([0.0, 1.0, 1.0, 2.0], POS[:4], QUAT[:4], True, 0.5)
        with self.assertWarns(RuntimeWarning):
            self.assertTrue(np.all(np.isnan(path.position(1.0))))
        for method in ('orientation', 'pose', 'T_WB'):
            with self.assertRaisesRegex(ValueError, "Times must be in strictly increasing order."):
                with self.assertWarns(RuntimeWarning):
                    getattr(path, method)(1.0)
        for t in (0.6, 1.4):
            with self.assertRaises(NoDataNearTimeException):
                path.pose(t)

        # Non-interpolating lookups take the first duplicate
        path = make_path([0.0, 1.0, 1.0, 2.0], POS[:4], QUAT[:4], False, 0.5)
        np.testing.assert_array_equal(path.pose(1.0), [[0.7071067811865475, -0.7071067811865477, 0.0, 1.9],
                                                       [0.7071067811865477, 0.7071067811865475, 0.0, -2.0],
                                                       [0.0, 0.0, 1.0, 0.3], [0.0, 0.0, 0.0, 1.0]])

    def test_combine_loop_closures_duplicate_leading_pair(self):
        """ Equal leading times: pose raises ValueError and idx brackets as {0, 1}. """
        path = make_path([5.0, 5.0, 6.0], POS[:3], QUAT[:3], True, 700.0)
        with self.assertRaises(ValueError):
            with self.assertWarns(RuntimeWarning):
                path.pose(5.0)
        self.assertEqual(set(path.idx(5.0)), {0, 1})

    def test_decimal_query_rejected(self):
        """ Decimal queries are rejected by the typechecked lookups. """
        path = make_path(TIMES, POS, QUAT, True, 0.6)
        for method in ('pose', 'T_WB', 'position', 'orientation'):
            with self.assertRaises((TypeError, TypeCheckError)):
                getattr(path, method)(Decimal('0.3'))

    def test_lookups_follow_mutations(self):
        """ In-place shifts, crops, float-array transforms and MG-style attribute reassignment are all seen. """
        path = make_path(TIMES, POS, QUAT, False, 0.6)
        self.assertEqual(path.position(0.0)[0], 1.1)
        path.shift_position(1.0, 0.0, 0.0)
        self.assertEqual(path.position(0.0)[0], 2.1)
        path.crop_data(Decimal('0.25'))
        self.assertEqual(path.t0, 0.25)
        path.apply_transformation_right_side(np.eye(4))
        np.testing.assert_array_equal(path.position(0.25), [2.9, -2.0, 0.3])

        # MG's combine_loop_closures reassigns the arrays directly
        path = make_path(TIMES, POS, QUAT, False, 0.6)
        path.timestamps = path.timestamps[1:]
        path.positions = path.positions[1:]
        path.orientations = path.orientations[1:]
        np.testing.assert_array_equal(path.position(0.0), POS[1])
        np.testing.assert_array_equal(path.orientation(0.0), QUAT[1])

    def test_odometry_data_lookups_and_cache_hook(self):
        """ OdometryData inherits the lookups; its cache hook still clears both its ROS cache and the float cache. """
        with unittest.mock.patch('builtins.print'):
            odom = OdometryData('world', 'body', TIMES, np.array(POS), np.array(QUAT), CoordinateFrame.FLU)
        odom.set_lookup_params(SequentialDataLookupParams(interp=True, time_tol=0.6))
        np.testing.assert_array_equal(odom.pose(0.3), golden_lookup(POSE_CASES, 0.3, True, 'pose'))
        odom.poses = ['stale']
        odom.shift_position(0.0, 1.0, 0.0)
        self.assertEqual(odom.poses, [])
        self.assertEqual(odom.position(0.0)[1], -1.3)


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestPathDataFromTimesAndPoses(unittest.TestCase):
    """ from_times_and_poses splits 4x4 poses like robotdatapy (translation column, scipy xyzw quaternion). """

    def test_golden(self):
        """ Positions and re-extracted (normalized) quaternions match robotdatapy bitwise. """
        poses = []
        for t in (0.0, 0.3, 0.6, 0.1):
            poses.append(np.array(golden_lookup(POSE_CASES, t, True, 'pose')))
        with unittest.mock.patch('builtins.print'):
            path = PathData.from_times_and_poses('world', [0.0, 1.0, 2.0, 3.0], poses, CoordinateFrame.FLU)
        self.assertIs(type(path), PathData)
        self.assertEqual((path.frame_id, path.frame), ('world', CoordinateFrame.FLU))
        np.testing.assert_array_equal(path.positions.astype(np.float64), FROM_POSES_POSITIONS_GOLDEN)
        np.testing.assert_array_equal(path.orientations.astype(np.float64), FROM_POSES_ORIENTATIONS_GOLDEN)
        self.assertEqual(path.get_lookup_params(), SequentialDataLookupParams())
        path.set_lookup_params(SequentialDataLookupParams(interp=True, time_tol=0.1))
        with self.assertRaises(NoDataNearTimeException) as ctx:
            path.pose(1.5)
        self.assertEqual(str(ctx.exception), "Desired time: 1.5. Closest time: [1.0, 2.0]")

    def test_non_4x4_rejected(self):
        """ Each pose must be a 4x4 transform. """
        with self.assertRaisesRegex(ValueError, "4x4"):
            PathData.from_times_and_poses('world', [0.0], [np.eye(3)], CoordinateFrame.FLU)


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestPathDataKimeraCsvAndEvo(unittest.TestCase):
    """ The Kimera-Multi GT csv writer and to_evo produce what robotdatapy's PoseData does. """

    def write(self, path: PathData) -> bytes:
        """ Writes path with to_kimera_multi_gt_csv into a fresh temp file and returns its bytes. """
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'traj.csv'
            out.write_text('stale contents that must be overwritten\n')
            path.to_kimera_multi_gt_csv(out)
            return out.read_bytes()

    def test_csv_bytes(self):
        """ ns times via int(t/1e-9), repr floats, w,x,y,z values under an x,y,z,w header, via the lookups. """
        for interp in (True, False):
            self.assertEqual(self.write(make_path(TIMES, POS, QUAT, interp, 0.6)), CSV_ROWS_GOLDEN)
        self.assertEqual(self.write(make_path([0.0, 1.0, 1.0, 2.0], POS[:4], QUAT[:4], False, 0.5)),
                         CSV_DUPLICATE_GOLDEN)
        big = make_path([1700000000.123456789, 1700000000.5, 1700000001.0], POS[:3], QUAT[:3], False, 0.1)
        self.assertEqual(self.write(big), CSV_BIG_TIMES_GOLDEN)

    def test_to_evo_matches_float_inputs(self):
        """ to_evo equals the PoseTrajectory3D robotdatapy builds from the float arrays (wxyz). """
        path = make_path(BIG_TIMES, POS[:4], QUAT[:4], True, 0.1)
        traj = path.to_evo()
        expected = PoseTrajectory3D(np.array(POS[:4]), np.array(QUAT[:4])[:, [3, 0, 1, 2]], np.array(BIG_TIMES))
        np.testing.assert_array_equal(traj.positions_xyz, expected.positions_xyz)
        np.testing.assert_array_equal(traj.orientations_quat_wxyz, expected.orientations_quat_wxyz)
        np.testing.assert_array_equal(traj.timestamps, expected.timestamps)


if __name__ == "__main__":
    unittest.main()
