# Copyright 2021 Yan Yan
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import io
import os

from setuptools import find_packages, setup

NAME = "spconv"
HPCC_SDK_VERSION = "3.10.2.6"

here = os.path.abspath(os.path.dirname(__file__))

about = {}
with io.open(
    os.path.join(here, "spconv", "version.py"), encoding="utf-8"
) as f:
    exec(f.read(), about)

VERSION = about["__version__"]
# Mars version identifier (PEP 440 local segment):
#   <framework-name><framework-version>-hpcc<SDK-version>
MARS_ID = f"{NAME}{VERSION}-hpcc{HPCC_SDK_VERSION}"
FULL_VERSION = f"{VERSION}+{MARS_ID}"

REQUIRED = [
    "numpy",
    "backports.cached-property",
    "tqdm",
    "typing-extensions",
    "rootpath",
    "torch",
    "torchvision",
]

setup(
    name=NAME,
    version=FULL_VERSION,
    description="spatial sparse convolution (pure-PyTorch backend, Mars HTHPCC)",
    author="Spconv Contributors",
    url="https://github.com/traveller59/spconv",
    license="Apache License 2.0",
    packages=find_packages(include=["spconv", "spconv.*"]),
    python_requires=">=3.8",
    install_requires=REQUIRED,
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: Apache Software License",
    ],
)