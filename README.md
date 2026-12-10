# Conda를 활용한 오픈소스 이미지 분류 실습 보고서

## 1. 문제 분석

오픈소스 Python 프로젝트는 실행에 필요한 Python 버전과 패키지가 서로 다를 수 있다. 기존 환경에 패키지를 계속 추가하면 버전이나 의존성이 충돌할 수 있으므로, 이 실습에서는 Conda로 독립적인 실행 환경을 만들었다. 이후 GitHub의 [PyTorch Image Models](https://github.com/huggingface/pytorch-image-models) 프로젝트를 복제하고, 사전 학습된 이미지 분류 모델로 새로운 사진 5장을 분류하였다. 분류 대상은 ImageNet 1,000개 항목 중 하나인 `banana`로 정하였다.

## 2. 실습 목표

새 Conda 가상환경에서 프로젝트를 처음부터 실행하고, `mobilenetv3_large_100` 모델이 바나나 사진 5장을 어떻게 분류하는지 확인하는 것이 목표였다. 가상환경 생성과 프로젝트 복제 과정을 화면으로 기록하고, 이미지별 분류 결과를 비교하여 결과가 달라진 이유를 고찰하였다.

## 3. 실습 내용

### 3.1. Conda 가상환경 생성

Anaconda Prompt에서 `my-timm-study`라는 새 가상환경을 Python 3.12로 생성하고 활성화하였다. 활성화 후 확인된 Python 버전은 3.12.16이었다. 별도 환경을 사용하여 이 실습에서 설치하는 패키지가 다른 Python 프로젝트에 영향을 주지 않게 하였다.

```bat
conda create -n my-timm-study python=3.12
conda activate my-timm-study
python --version
```

아래 화면에서 가상환경 생성이 완료되고 프롬프트 앞에 `(my-timm-study)`가 표시된 것을 확인할 수 있다.

<p align="center"><a href="screenshots/01-conda-environment.png"><img src="screenshots/01-conda-environment.png" alt="Conda 가상환경 생성 및 활성화 화면" width="550"></a></p>

### 3.2. 오픈소스 프로젝트 복제 및 패키지 설치

실습 경로에서 PyTorch Image Models 저장소를 새로 복제하고 프로젝트 폴더로 이동하였다. 그 후 저장소의 `requirements.txt`에 적힌 패키지를 설치하였다.

```bat
git clone https://github.com/huggingface/pytorch-image-models.git
cd pytorch-image-models
pip install -r requirements.txt
```

다음 화면에는 `git clone` 명령과 복제 완료 메시지가 나타난다.

<p align="center"><a href="screenshots/02-project-clone.png"><img src="screenshots/02-project-clone.png" alt="프로젝트 복제 완료 화면" width="550"></a></p>

처음 추론 스크립트를 실행했을 때 `No module named 'pandas'` 오류가 발생하였다. `pip install pandas` 명령으로 빠진 패키지를 추가 설치하였으며, 설치 완료 메시지를 확인하였다.

<p align="center"><a href="screenshots/03-pandas-install.png"><img src="screenshots/03-pandas-install.png" alt="pandas 설치 화면" width="550"></a></p>

### 3.3. 이미지 준비 및 모델 실행

바나나 사진 5장을 프로젝트 최상단의 `images` 폴더에 넣었다. 사진은 서로 다른 Wikimedia Commons 자료를 사용하였고, 각 사진의 출처는 아래에 기록하였다.

- `banana_01.jpg`의 출처는 [Banana (1).jpg](https://commons.wikimedia.org/wiki/File:Banana_(1).jpg)이다.
- `banana_02.jpg`의 출처는 [Banana.arp.750pix.jpg](https://commons.wikimedia.org/wiki/File:Banana.arp.750pix.jpg)이다.
- `banana_03.jpg`의 출처는 [Banana on white background.jpg](https://commons.wikimedia.org/wiki/File:Banana_on_white_background.jpg)이다.
- `banana_04.jpg`의 출처는 [Bunch of bananas.JPG](https://commons.wikimedia.org/wiki/File:Bunch_of_bananas.JPG)이다.
- `banana_05.jpg`의 출처는 [Banana pic.jpg](https://commons.wikimedia.org/wiki/File:Banana_pic.jpg)이다.

과제에서 지정한 `mobilenetv3_large_100` 모델을 사전 학습된 가중치와 함께 CPU에서 실행하였다. `--topk 5`는 사진마다 확률이 높은 분류 항목 5개를 출력하며, `--workers 0`과 `--batch-size 1`은 실습 자료의 설정을 따른 것이다.

```bat
python inference.py --data-dir ./images --model mobilenetv3_large_100 --pretrained --device cpu --topk 5 --workers 0 --batch-size 1
```

### 3.4. 분류 결과

최종 실행 로그의 `Predict: [0/5]`에서 사진 5장이 처리된 것을 확인하였다. 다섯 사진 모두 1순위 분류 결과가 `banana`였다. 아래에는 각 사진의 상위 5개 분류 항목과 출력된 확률을 순서대로 모두 적었다. 확률은 실행 로그의 소수 값을 백분율로 바꿔 소수점 넷째 자리까지 표시하였다.

[최종 실행 로그 원문](results/final-run.txt)에는 이미지 5장의 상위 5개 분류 항목과 확률이 모두 기록되어 있다.

**`banana_01.jpg`**는 바나나 한 개가 흰 배경에 놓인 사진이다. 1순위는 banana(95.9131%)였고, 이어서 hook, claw(0.2321%), orange(0.1951%), toilet seat(0.1541%), puck, hockey puck(0.0659%)가 나왔다.

**`banana_02.jpg`**는 탁자 위의 노란 바나나 묶음 사진이다. 1순위는 banana(92.9616%)였고, 이어서 lemon(0.5680%), orange(0.5579%), spaghetti squash(0.3779%), acorn squash(0.2911%)가 나왔다.

**`banana_03.jpg`**는 바나나 한 개가 흰 배경에 놓인 사진이다. 1순위는 banana(96.1371%)였고, 이어서 zucchini, courgette(0.1915%), cucumber, cuke(0.1283%), slug(0.1203%), spaghetti squash(0.1072%)가 나왔다.

**`banana_04.jpg`**는 노란 바나나 묶음 사진이다. 1순위는 banana(95.5919%)였고, 이어서 orange(0.1003%), pineapple, ananas(0.0985%), motor scooter, scooter(0.0389%), broccoli(0.0337%)가 나왔다.

**`banana_05.jpg`**는 초록색 바나나가 많이 모여 있는 사진이다. 1순위는 banana(47.0715%)였고, 이어서 broccoli(14.7423%), artichoke, globe artichoke(10.9365%), grocery store, grocery, food market, market(5.3718%), pot, flowerpot(0.5558%)가 나왔다.

최종 실행 결과가 한 화면에 모두 들어가지 않아, 아래의 연속 캡처 5장에 나누어 기록하였다. 첫 화면에는 `Predict: [0/5]`가 표시되고 마지막 화면에는 출력이 끝난 뒤의 명령 프롬프트가 표시된다. 화면 사이에 일부 출력이 겹치므로 사진별 항목과 확률을 빠짐없이 확인할 수 있다. 작게 표시된 캡처를 클릭하면 원본 크기로 볼 수 있다.

<p align="center"><a href="screenshots/07-final-result-1.png"><img src="screenshots/07-final-result-1.png" alt="최종 분류 결과 화면 1" width="330"></a> <a href="screenshots/08-final-result-2.png"><img src="screenshots/08-final-result-2.png" alt="최종 분류 결과 화면 2" width="330"></a></p>

<p align="center"><a href="screenshots/09-final-result-3.png"><img src="screenshots/09-final-result-3.png" alt="최종 분류 결과 화면 3" width="330"></a> <a href="screenshots/10-final-result-4.png"><img src="screenshots/10-final-result-4.png" alt="최종 분류 결과 화면 4" width="330"></a></p>

<p align="center"><a href="screenshots/11-final-result-5.png"><img src="screenshots/11-final-result-5.png" alt="최종 분류 결과 화면 5" width="330"></a></p>

## 4. 결과 고찰

실습 중 세 가지 실행 문제를 해결하였다. 첫째, 초기 실행에서는 `pandas`가 설치되지 않아 스크립트의 import 단계에서 멈췄다. 필요한 패키지를 설치한 뒤 다음 단계까지 실행할 수 있었다. 둘째, Windows의 Smart App Control 정책이 `pandas`의 실행 파일을 차단하여 다시 오류가 발생하였다. 이 컴퓨터의 보안 설정을 조정한 뒤 모델을 불러올 수 있었다. 셋째, `images` 폴더가 비어 있었을 때는 `Found 0 images` 오류가 발생하였다. 사진 5장을 폴더에 넣은 후 추론을 진행하였다.

<p align="center"><a href="screenshots/04-windows-block.png"><img src="screenshots/04-windows-block.png" alt="Windows 애플리케이션 제어 차단 오류" width="330"></a> <a href="screenshots/05-no-images.png"><img src="screenshots/05-no-images.png" alt="이미지가 없는 폴더에서 발생한 오류" width="330"></a></p>

한때 동일한 사진이 `images`와 그 하위 폴더에 중복으로 들어 있어 결과가 10건 출력되었다. 중복을 제거하고 다시 실행하여 최종적으로 5건의 결과를 얻었다. 네 장의 노란 바나나 사진은 1순위 확률이 약 93~96%였지만, 초록색 바나나가 여러 송이 모여 있는 `banana_05.jpg`는 47.07%였다. 색과 구도가 다른 사진에서는 모델의 확신이 낮아질 수 있음을 결과에서 확인하였다. 다만 다섯 장 모두 바나나가 1순위였으므로 이번 입력에서는 분류 대상 자체는 맞혔다.

`conda create`는 독립적인 Python 환경을 만들고, `conda activate`는 그 환경을 현재 터미널에서 사용하도록 전환한다. `git clone`은 GitHub 저장소의 파일을 로컬 컴퓨터로 복제한다. `pip install -r requirements.txt`는 프로젝트 관리자가 지정한 패키지들을 설치하지만, 이번 실행에서 필요했던 `pandas`는 별도로 설치해야 했다. `python inference.py`는 준비한 이미지에 모델을 적용해 분류 결과를 출력한다.

이번 실습을 통해 프로젝트별 가상환경을 사용하는 이유, `requirements.txt`를 이용한 설치 방법, 누락된 패키지와 실행 환경의 오류를 해결하는 과정을 확인하였다.
