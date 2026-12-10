# Conda를 활용한 오픈소스 이미지 분류 실습 보고서

## 1. 문제 분석

오픈소스 Python 프로젝트를 실행할 때는 프로젝트가 사용하는 Python 버전과 패키지를 맞춰야 한다. 기존 환경에 패키지를 계속 추가하면 다른 프로젝트의 의존성과 충돌할 수 있어, 이번 실습에서는 Conda로 환경을 따로 만들었다. 이 환경에서 [PyTorch Image Models](https://github.com/huggingface/pytorch-image-models)를 복제하여 실행하였다. 분류 대상으로는 ImageNet 1,000개 항목 중 `banana`를 골랐고, 같은 대상이라도 사진에 따라 분류 결과가 어떻게 달라지는지 비교하였다.

## 2. 실습 목표

새 Conda 가상환경을 만든 뒤 프로젝트 복제와 패키지 설치부터 진행하였다. `mobilenetv3_large_100` 모델로 서로 다른 바나나 사진 5장을 분류하고, 사진별 상위 5개 항목과 1순위 확률을 비교하고자 하였다.

## 3. 실습 내용

### 3.1. Conda 가상환경 생성

Anaconda Prompt에서 Python 3.12를 사용하는 `my-timm-study` 환경을 만들고 활성화하였다. `python --version`을 실행해 확인한 버전은 3.12.16이었다.

```bat
conda create -n my-timm-study python=3.12
conda activate my-timm-study
python --version
```

아래 화면에서 가상환경 생성이 완료되고 프롬프트 앞에 `(my-timm-study)`가 표시된 것을 확인할 수 있다.

<p align="center"><a href="screenshots/01-conda-environment.png"><img src="screenshots/01-conda-environment.png" alt="Conda 가상환경 생성 및 활성화 화면" width="550"></a></p>

### 3.2. 오픈소스 프로젝트 복제 및 패키지 설치

`git clone`으로 원본 저장소를 새로 복제한 뒤 `pytorch-image-models` 폴더로 이동하였다. 여기서 `requirements.txt`에 적힌 패키지를 설치하였다.

```bat
git clone https://github.com/huggingface/pytorch-image-models.git
cd pytorch-image-models
pip install -r requirements.txt
```

다음 화면에는 `git clone` 명령과 복제 완료 메시지가 나타난다.

<p align="center"><a href="screenshots/02-project-clone.png"><img src="screenshots/02-project-clone.png" alt="프로젝트 복제 완료 화면" width="550"></a></p>

패키지를 설치한 뒤 추론 스크립트를 실행하였으나 `No module named 'pandas'` 오류가 발생하였다. `pip install pandas`로 누락된 패키지를 설치하였고, 아래 화면에서 설치 완료 메시지를 확인하였다.

<p align="center"><a href="screenshots/03-pandas-install.png"><img src="screenshots/03-pandas-install.png" alt="pandas 설치 화면" width="550"></a></p>

### 3.3. 이미지 준비 및 모델 실행

Wikimedia Commons에서 서로 다른 바나나 사진 5장을 골라 프로젝트 최상단의 `images` 폴더에 넣었다. 실행 결과와 원본 사진을 비교할 수 있도록 파일 이름과 출처를 연결해 두었다.

- `banana_01.jpg`의 출처는 [Banana (1).jpg](https://commons.wikimedia.org/wiki/File:Banana_(1).jpg)이다.
- `banana_02.jpg`의 출처는 [Banana.arp.750pix.jpg](https://commons.wikimedia.org/wiki/File:Banana.arp.750pix.jpg)이다.
- `banana_03.jpg`의 출처는 [Banana on white background.jpg](https://commons.wikimedia.org/wiki/File:Banana_on_white_background.jpg)이다.
- `banana_04.jpg`의 출처는 [Bunch of bananas.JPG](https://commons.wikimedia.org/wiki/File:Bunch_of_bananas.JPG)이다.
- `banana_05.jpg`의 출처는 [Banana pic.jpg](https://commons.wikimedia.org/wiki/File:Banana_pic.jpg)이다.

`mobilenetv3_large_100` 모델에 사전 학습된 가중치를 불러와 CPU에서 추론하였다. 입력 폴더는 `./images`로 지정하였고, `--topk 5`를 사용하여 각 사진에서 확률이 높은 항목 5개를 확인하였다.

```bat
python inference.py --data-dir ./images --model mobilenetv3_large_100 --pretrained --device cpu --topk 5 --workers 0 --batch-size 1
```

### 3.4. 분류 결과

실행 시작 로그의 `Predict: [0/5]`로 처리 대상이 5장임을 확인하였고, 최종 출력에서도 파일별 분류 결과가 총 5건인지 확인하였다. 다섯 사진 모두 1순위는 `banana`였다. 아래에는 사진별 상위 5개 항목을 출력 순서대로 적고, 확률은 백분율로 바꿔 소수점 넷째 자리까지 표시하였다.

[최종 실행 로그 원문](results/final-run.txt)에는 이미지 5장의 상위 5개 분류 항목과 확률이 모두 기록되어 있다.

**`banana_01.jpg`**는 바나나 한 개가 흰 배경에 놓인 사진이다. 1순위는 banana(95.9131%)였고, 이어서 hook, claw(0.2321%), orange(0.1951%), toilet seat(0.1541%), puck, hockey puck(0.0659%)가 나왔다.

**`banana_02.jpg`**는 탁자 위의 노란 바나나 묶음 사진이다. 1순위는 banana(92.9616%)였고, 이어서 lemon(0.5680%), orange(0.5579%), spaghetti squash(0.3779%), acorn squash(0.2911%)가 나왔다.

**`banana_03.jpg`**는 바나나 한 개가 흰 배경에 놓인 사진이다. 1순위는 banana(96.1371%)였고, 이어서 zucchini, courgette(0.1915%), cucumber, cuke(0.1283%), slug(0.1203%), spaghetti squash(0.1072%)가 나왔다.

**`banana_04.jpg`**는 노란 바나나 묶음 사진이다. 1순위는 banana(95.5919%)였고, 이어서 orange(0.1003%), pineapple, ananas(0.0985%), motor scooter, scooter(0.0389%), broccoli(0.0337%)가 나왔다.

**`banana_05.jpg`**는 초록색 바나나가 많이 모여 있는 사진이다. 1순위는 banana(47.0715%)였고, 이어서 broccoli(14.7423%), artichoke, globe artichoke(10.9365%), grocery store, grocery, food market, market(5.3718%), pot, flowerpot(0.5558%)가 나왔다.

아래 캡처는 위 분류 결과가 출력된 화면이다. 첫 번째에는 1·2번, 두 번째에는 3·4번, 세 번째에는 5번 사진의 분류 결과가 나온다. 캡처는 본문에서 작게 배치하였으며 클릭하면 원본 크기로 볼 수 있다.

<p align="center"><a href="screenshots/07-final-result-1.png"><img src="screenshots/07-final-result-1.png" alt="최종 분류 결과 화면 1" width="330"></a> <a href="screenshots/08-final-result-2.png"><img src="screenshots/08-final-result-2.png" alt="최종 분류 결과 화면 2" width="330"></a></p>

<p align="center"><a href="screenshots/09-final-result-3.png"><img src="screenshots/09-final-result-3.png" alt="최종 분류 결과 화면 3" width="330"></a></p>

## 4. 결과 고찰

`requirements.txt`에 적힌 패키지를 설치했지만, 실제 실행에서는 `pandas`를 따로 설치해야 했다. 그 뒤에도 Windows Smart App Control에서 DLL을 차단해 오류가 발생하였다. 패키지가 설치되지 않은 경우와 설치됐지만 운영체제에서 로딩을 막는 경우는 원인이 달랐다. 보안 설정을 조정한 뒤 모델을 불러올 수 있었다. 모델을 불러온 뒤에는 `images` 폴더가 비어 있어 `Found 0 images` 오류가 났고, 입력 폴더에 사진을 넣은 뒤 추론을 진행하였다.

<p align="center"><a href="screenshots/04-windows-block.png"><img src="screenshots/04-windows-block.png" alt="Windows 애플리케이션 제어 차단 오류" width="330"></a> <a href="screenshots/05-no-images.png"><img src="screenshots/05-no-images.png" alt="이미지가 없는 폴더에서 발생한 오류" width="330"></a></p>

추론이 정상적으로 끝났을 때도 처음에는 결과가 10건 나왔다. 같은 사진이 `images`와 그 하위 폴더에 중복으로 들어 있었기 때문이다. 중복 파일을 정리한 뒤 다시 실행하니 결과가 5건으로 줄었다. 오류 없이 실행되었다는 것만으로는 원하는 사진만 처리했는지 알 수 없으므로, 입력 파일과 출력 건수도 함께 확인해야 한다고 보았다.

1순위 항목은 다섯 장에서 모두 같았지만, 모델이 `banana`에 부여한 확률은 앞선 네 장에서 약 93~96%였고 초록색 바나나 묶음인 `banana_05.jpg`에서는 47.0715%였다. 마지막 사진에서는 `broccoli`와 `artichoke, globe artichoke`도 상위에 올라왔다. 사진 한 장만으로 색이나 구도가 확률 차이의 원인이라고 단정할 수는 없지만, 1순위만 비교했다면 이 차이를 확인하기 어려웠을 것이다.
