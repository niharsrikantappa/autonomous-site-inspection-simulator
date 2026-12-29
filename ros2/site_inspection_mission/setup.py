from setuptools import setup
package_name = 'site_inspection_mission'
setup(
    name=package_name, version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', ['launch/mission.launch.py']),
        ('share/' + package_name + '/config', ['config/checkpoints.yaml']),
    ],
    install_requires=['setuptools'], zip_safe=True,
    maintainer='Nihar Srikantappa', maintainer_email='niharsrikantappa@users.noreply.github.com',
    description='Five-checkpoint Nav2 site-inspection mission with metrics logging',
    license='MIT',
    entry_points={'console_scripts': ['mission_runner = site_inspection_mission.mission_runner:main']},
)
