from setuptools import find_packages, setup
from glob import glob
from os.path import isfile
setup(name='osp_exploration', version='0.1.0', packages=find_packages(),
      data_files=[('share/ament_index/resource_index/packages', ['resource/osp_exploration']),
                  ('share/osp_exploration', ['package.xml','LICENSE']),
                  *[(f'share/osp_exploration/{d}', [p for p in glob(f'{d}/*') if isfile(p)]) for d in ['launch','config','rviz','web']]],
      install_requires=['setuptools'], tests_require=['pytest'], zip_safe=True,
      maintainer='OSP project', maintainer_email='student@example.com',
      description='Frontier exploration and unknown-size ArUco localization', license='Apache-2.0',
      entry_points={'console_scripts': [f'{n} = osp_exploration.{n}:main' for n in ['explorer','marker_detector','mission','velocity_gate','sim_sensor_adapter','scan_projector','scan_conditioner','dashboard','prior_mapper']]})
