from setuptools import setup
setup(name='autopilot_package', version='0.1.0', packages=['autopilot_package'],
      data_files=[('share/ament_index/resource_index/packages', ['resource/autopilot_package']),
                  ('share/autopilot_package', ['package.xml', 'LICENSE'])],
      install_requires=['setuptools'], zip_safe=True,
      maintainer='OSP project', maintainer_email='osp@example.invalid',
      description='Jazzy adaptation of Exploration_TargetLocalisation', license='Apache-2.0',
      entry_points={'console_scripts': ['autopilot=autopilot_package.autopilot:main']})
