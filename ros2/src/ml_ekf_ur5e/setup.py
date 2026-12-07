from glob import glob
from setuptools import find_packages, setup

package_name = 'ml_ekf_ur5e'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['tests']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.py')),
        ('share/' + package_name + '/config', glob('config/*')),
        ('share/' + package_name + '/rviz', glob('rviz/*.rviz')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Joaquin Philco',
    maintainer_email='joaquinphilco@hotmail.com',
    description='6-DOF UR5e rig: MuJoCo truth, live B1 / B1-aug / GRU / S4D / Adaptive-Q / RF estimators, RViz',
    license='TODO',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'ur5e_sim = ml_ekf_ur5e.sim_node:main',
            'ur5e_estimator = ml_ekf_ur5e.estimator_node:main',
            'ur5e_monitor = ml_ekf_ur5e.monitor_node:main',
            'recorder = ml_ekf_ur5e.recorder_node:main',
            'make_dataset = ml_ekf_ur5e.make_dataset:main',
            'gru_dyn = ml_ekf_ur5e.gru_dyn:main',
            'adaptive_q = ml_ekf_ur5e.adaptive_q:main',
            'rf = ml_ekf_ur5e.rf:main',
        ],
    },
)
