from glob import glob
from setuptools import setup

setup(name='osp_tb4', version='0.1.0', packages=['osp_tb4'],
      data_files=[('share/ament_index/resource_index/packages', ['resource/osp_tb4']),
                  ('share/osp_tb4', ['package.xml']),
                  ('share/osp_tb4/launch', glob('launch/*.py'))],
      install_requires=['setuptools'], zip_safe=True,
      maintainer='OSP project', maintainer_email='osp@example.invalid',
      description='Isaac Sim TurtleBot4 RGB-D target localisation and bringup',
      license='Apache-2.0',
      entry_points={'console_scripts': ['aruco_depth=osp_tb4.aruco_depth:main']})
