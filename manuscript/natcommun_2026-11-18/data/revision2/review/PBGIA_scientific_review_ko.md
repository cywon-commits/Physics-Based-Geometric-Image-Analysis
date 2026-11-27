# PBGIA 초안 과학 검토

검토일: 2026-11-18

검토 대상: `PBGIA_NatCommun_main_draft.pdf` 21쪽 및 `PBGIA_NatCommun_SI_draft.pdf` 27쪽. 아래 쪽수는 PDF의 1부터 시작하는 페이지 번호이며, 본문의 행 번호와 수식 번호를 함께 표시했다. 초안의 저자용 메모는 검토 대상 텍스트로만 취급했다.

## 전체 판단

알고리즘의 아이디어와 보고된 성능이 전부 틀렸다는 근거는 없다. 비대칭 결합의 비보존성, total variation의 coarea 표현, projective director의 반정수 결함, 조건을 충족한 Gauss map과 Euler characteristic의 관계는 타당한 수학적 기반을 가진다.

다만 현재 초안에는 **명확한 수식 오류, 실제 초기조건과 모순되는 설명, 특수한 모형의 결과를 보편적인 정확한 법칙으로 확장한 주장, 서로 일치하지 않는 방법 기술**이 있다. 특히 논문의 차별점인 '정확한 이론이 측정과 실패를 모두 예측한다'는 주장은 현재 표현보다 좁혀야 한다. 내 판단으로는 핵심 이론 설명과 재현성 기술에 상당한 수정이 필요하다.

검토는 PDF의 수식·논리·보고된 수치에 근거한다. 주요 수식 페이지는 렌더링하여 원문과 대조했고, 일부 주장에는 독립적인 대수 계산과 반례를 만들었다. 저자 코드와 원자료 전체를 재실행한 검토는 아니다. 문서에 제시된 공개 저장소는 이번 웹 도구에서 접근되지 않아 코드 버전을 확인하지 못했다. 따라서 수식의 오류와 벤치마크 수치의 오류를 구분한다.

## 1. Reciprocal/nonreciprocal 분해의 부호가 뒤바뀌어 있다

**분류: 명확한 대수 오류 / 확신 높음**

위치: SI 2쪽, 식 (S6), 그 아래 Hamiltonian 설명; 본문 2쪽 60–63행.

논문은 주기 경계의 centered difference에 대해 `G* = -G`라고 정의하면서, 다음 두 결합 중 첫 번째를 reciprocal이라고 표시한다.

\[
\frac D2\begin{pmatrix}Gs\\-G^*v\end{pmatrix}
+\frac D2\begin{pmatrix}Gs\\+G^*v\end{pmatrix}.
\]

상호적인 결합은 전체 블록 행렬이 자기수반이어야 한다. 위쪽 블록이 `G`이면 아래쪽 블록은 `G*`이어야 하므로 **두 항의 reciprocal/nonreciprocal 표기가 반대**다. 정확한 표기는

\[
\underbrace{\frac D2\begin{pmatrix}Gs\\+G^*v\end{pmatrix}}_{\text{reciprocal}}
+\underbrace{\frac D2\begin{pmatrix}Gs\\-G^*v\end{pmatrix}}_{\text{nonreciprocal}}.
\]

논문에 적힌 에너지 `E_ch=-(D/2)<v,Gs>`를 직접 미분해도 `H_s=+(D/2)G*v`가 나오므로 같은 결론이다. 실제 전체 업데이트의 아래 결합이 0이라는 점과 전체 결합이 비대칭이라는 점은 유지된다. 이 오류만으로 '전체 모델이 gradient model이 아니다'라는 결론까지 부정되는 것은 아니다.

**수정 요청:** 식 (S6)의 부호/표기를 바로잡고, 이후 reciprocal 부분에 관한 해석이 올바른 항을 사용했는지 점검한다.

## 2. Chirality 대칭은 nonreciprocity만의 증거가 아니다

**분류: 명확한 추론 오류 / 확신 높음**

위치: 본문 2쪽 67–70행; SI 2쪽, Exact symmetries (S4) 및 다음 문단.

`(D,v)->(-D,-v)`에서 scalar field가 그대로라는 covariance 자체는 이 업데이트에서 맞다. 그러나 논문은 이 대칭을 nonreciprocity의 signature라고 해석한다.

반례는 reciprocal Hamiltonian `E_ch=-D<v,Gs>`다. `D`와 `v`를 함께 반전하면 이 에너지도 불변이고, 그로부터 얻은 reciprocal field도 같은 covariance를 갖는다. D를 고정하고 chirality만 바꾸는 것과 D 및 chirality를 함께 바꾸는 것은 다르다. D의 부호가 선호 chirality를 정하는 통상적인 reciprocal 모델과도 공동 반전 대칭은 양립한다.

**수정 요청:** 대칭 자체는 남기되, 그것만으로 비상호성을 식별한다는 문장을 삭제한다. 비상호성은 결합 블록의 비대칭성으로 설명하면 충분하다.

## 3. 3D Steiner 보정식의 계수가 2배 다르다

**분류: 명확한 수식 오류 또는 정의 불일치 / 확신 높음**

위치: SI 4쪽, 식 (S15); SI 9쪽, §3.2의 구 보정 설명.

식 (S15)는

\[
I_{\rm TV}^{(3D)}=S+2M\langle u\rangle+2\pi\chi\langle u^2\rangle
\]

로 쓰여 있다. 논문 다른 부분처럼 χ가 **물체 영역**의 Euler characteristic이라면 마지막 계수는 `4πχ`여야 한다. 반지름 R인 구형 물체를 대입하면

\[
4\pi(R+u)^2=4\pi R^2+8\pi Ru+4\pi u^2,
\qquad\chi(B^3)=1
\]

이므로 즉시 확인된다. `2πχ`는 χ를 **경계면**의 Euler characteristic으로 쓸 때 맞다. 구의 경계면은 χ=2다. 같은 식의 2D 항과 논문 전체에서 쓰는 영역 χ를 생각하면, 현재 표기는 정의가 일관되지 않는다.

SI 9쪽의 `〈u²〉=0.525`에서 상대 보정을 `0.53/R²`라고 한 것은 오히려 올바른 `4π` 계수와 일치한다. 따라서 수식 오기일 가능성도 있으며, 이 항목으로 3D 벤치마크 숫자가 잘못됐다고 단정할 수는 없다.

**수정 요청:** χ를 영역과 경계면으로 구별하고 (S15)를 정정한다. 관련 보정 및 그림의 실제 계산식도 확인한다.

## 4. '첫 업데이트에서 고립 잡음 제거'는 제시된 초기화와 맞지 않는다

**분류: 구체적 계산 반례 및 문서 내부 모순 / 확신 높음**

위치: 본문 3쪽 89–96행, 식 (3); SI 3쪽 §2.2(i), 식 (S12); SI 12쪽 §3.5의 (e).

정확한 한 단계 부호 조건은

\[
\operatorname{sgn}s_i^{new}
=\operatorname{sgn}\left(J\sum_{j\in NN(i)}s_j+h f_i\right).
\]

이웃의 **부호 개수만** 사용하는 `h>J(z_out-z_in)`는 이웃 scalar가 ±1인 Ising 극한에서 얻는 조건이다. SI는 이 가정을 적지만, 본문과 일부 SI 설명은 이를 일반적인 정확한 threshold 및 첫 단계 제거 법칙으로 확장한다.

예를 들어 고립된 양의 픽셀과 음의 배경, 기본값 J=1, h=2를 생각하자. 통상적인 signed Euclidean distance 차이로 초기화하면 네 축 이웃의 거리는 -1이다. 제시된 `s^(0)=tanh(ξ/2.3)`를 사용하면

\[
H_s=2-4\tanh(1/2.3)=+0.362758\ldots>0.
\]

따라서 그 픽셀은 첫 업데이트 뒤에도 양의 부호를 유지한다. transverse field의 값은 이 부호 판단에 영향을 주지 않는다. SI 12쪽의 '고립 결함은 처음 두 업데이트 동안 살아 있고 N=5까지 제거된다'는 보고와도 첫 단계 제거 설명이 충돌한다.

Hs에 D가 명시적으로 없더라도, 반복 중인 이웃 s는 정규화 분모와 v를 통해 D에 의존한다. 그러므로 전체 필터링 동역학의 D 독립성도 일반적인 정확한 결론은 아니다. SI의 'up to corrections' 수준으로 제한해야 한다.

**수정 요청:** 정확한 scalar 부호식과 Ising 근사를 구분하고, 첫 단계 제거 문장을 실제 초기화 및 SI 수렴 결과에 맞춘다.

## 5. 결함쌍 소멸 상수 0.4413은 일반적인 정확한 법칙이 아니다

**분류: 특수 모형의 과도한 일반화 / 확신 높음**

위치: 본문 6쪽 201–205행; SI 6–7쪽, 식 (S24)–(S25); SI 8쪽 Supplementary Table 1.

SI의 core law는 `q0=e^(±iθ)`라는 단위 진폭의 이상적인 초기장을 가정한다. 쌍의 소멸 상수는 두 core를 잇는 선분이 만드는 특정 위상장에 대해 계산한다. 일반적인 복소장에서는 **진폭 분포와 주변 결함/배경**도 convolution 결과에 영향을 준다. 실제 PBGIA의 `q0=(v_x+i v_y)^2`는 벽 주변과 배경에서 진폭이 크게 달라진다.

Gaussian convolution만으로 거리 d에 관한 보편 상수가 나오지 않는다는 직접적인 반례는 다음과 같다. 격자 간격 a와 구별하기 위해 core 반간격을 b로 쓰자.

\[
q_0(x,y)=e^{-(x^2+y^2)/(2L^2)}
\left[(x^2+y^2-b^2)+2iby\right].
\]

이 유계·매끄러운 복소장은 `(±b,0)`에 서로 반대인 phase winding, 즉 director charge ±1/2를 가진다. d=2b다. 표준편차 σ의 isotropic Gaussian으로 convolution하면 양의 envelope를 제외한 다항식은

\[
\mu^2(x^2+y^2)+2\tau^2-b^2+2ib\mu y,
\quad
\mu=\frac{L^2}{L^2+\sigma^2},
\quad
\tau^2=\frac{L^2\sigma^2}{L^2+\sigma^2}
\]

이다. 따라서 소멸 시점은

\[
\sigma_c^2=\frac{b^2L^2}{2L^2-b^2}.
\]

L=b이면 `σc=b=0.5d`로, 0.4413d가 아니다. 전체 진폭을 작게 조절해도 결함은 그대로이고, 적절한 양의 trace를 택하면 양의 준정부호 orientation tensor로 표현할 수 있다. 이 반례는 저자의 특정 synthetic texture 결과가 틀렸다는 증거가 아니라, **Gaussian scale space라는 사실만으로 보편적 법칙을 도출할 수 없다는 증거**다.

또한 고정 영역의 총 charge가 σ에 따라 보존되려면, 변화 과정 내내 경계 Γ에서 `qσ≠0`이어야 한다. 결함이 경계를 통과하면 총 charge는 달라질 수 있다. SI 6쪽은 이를 올바르게 적지만, 본문 6쪽 202행은 조건을 생략한다.

**수정 요청:** core/pair 법칙을 특정 초기장에 대한 analytic benchmark로 표시하고, 실제 데이터에서의 오차와 적용 조건을 별도로 검증한다. 본문의 charge 보존 문장에 경계 조건을 넣는다.

## 6. Bulk 선형화는 전역 수렴이나 업데이트 수의 상한을 증명하지 않는다

**분류: 국소 결과의 과도한 일반화 / 확신 높음**

위치: 본문 5쪽 156–171행, 식 (6); 본문 9쪽 297–298행; SI §3.5.

`λ=zJ/(zJ+h)`는 포화된 균일 영역 근처에서 transverse perturbation을 선형화한 감쇠율이다. 벽을 포함한 전체 비선형 mapping의 contraction constant가 아니다.

실제로 짝수 크기의 주기 격자에서 checkerboard `f_i=(-1)^(sum coordinates)`, `v_i=0`, `s_i=f_i`를 잡으면 centered `Gs=0`이다. z=2d, h<zJ에서

\[
s=f\ \mapsto\ -f\ \mapsto\ f
\]

라는 정확한 2주기가 생긴다. 첫 상태에서 `Hs=(h-zJ)f`, 다음 상태에서 `Hs=(h+zJ)f`이기 때문이다. J=D=1, h=2인 기본값의 2D 및 3D 모두 해당한다.

이 반례는 논문에 나온 거리변환 초기조건과 모든 benchmark가 발산한다는 주장이 아니다. 식 (6)만으로 모든 입력과 상태에 대한 수렴 상한을 주장할 수 없다는 뜻이다.

**수정 요청:** N=20 또는 30의 충분성을 시험한 입력군에 대한 경험적 결과로 적고, 전역 'bound'라는 표현은 실제 수렴 정리를 제시하지 않는 한 삭제한다. 고주파 입력과 wall mode의 안정성을 별도로 조사할 수 있다.

## 7. Layer-cake 항등식은 연속 source와 threshold stack의 출력 동등성을 증명하지 않는다

**분류: 비선형 연산에 대한 잘못된 추론 / 확신 높음**

위치: SI 22쪽, 식 (S32) 아래; SI 23쪽 Table 5의 제목; 본문 7쪽 234–242행.

`2g-1=∫sign(g-t)dt`는 **입력 source**의 정확한 항등식이다. 하지만 generator에는 `T(H)=H/|H|`라는 비선형 정규화가 있으므로

\[
T\left(\int H_tdt\right)\ne\int T(H_t)dt
\]

가 일반적이다. Total variation과 곡률 보정까지 더하면 출력 readout도 비선형이다. 각 출력장의 level set에 적용되는 coarea 식이 입력별 generator의 평균 교환을 보장하지 않는다.

한 단계만 보더라도 transverse neighbor field=4, scalar neighbor field=0, h=2, g=1/4에서 연속 source의 scalar 출력은 `-1/√17≈-0.24254`이고, binary source들의 가중평균은 `-1/√20≈-0.22361`이다. 잡음이 없어도 서로 다르다.

SI Table 5의 clean MARE 0.26–0.28% 대 0.27%는 관찰된 정확도가 비슷하다는 근거다. 같은 이미지에서 두 추정치가 일치한다는 증명은 아니며, 서로 다른 오차가 같은 평균을 가질 수도 있다.

**수정 요청:** 'therefore coincide' 또는 'equivalent'를 이론적으로 제한된 근사 또는 해당 실험에서 관찰한 유사 성능으로 바꾼다. 동등성 주장을 유지하려면 선형 응답의 조건과 잔차를 제시한다.

## 8. 파라미터 선택 과정이 본문과 SI에서 서로 다르다

**분류: 명확한 방법 기술 불일치 / 확신 높음**

위치: 본문 4쪽 132–133행, 10쪽 341–342행; SI 10쪽 §3.4 대 SI 17쪽 'Readout selection'.

본문과 SI §3.4는 훈련 집합에서 `h/J∈{1.5,2}` 및 metrication 형태를 선택했다고 설명한다. 반면 SI 17쪽에는 다음 후보를 평가했다고 적혀 있다.

- h/J: 0.7, 1, 1.5, 2, 2.5, 3
- D/J: 0.5, 1, 2, 3
- stencil weight: 차원별 세 값
- orientation-averaged 또는 direction-resolved metrication
- 추가로 Gaussian curvature를 포함한 3D law
- 후보마다 planar walls, disks, spheres로 상수를 다시 피팅

앞의 네 축을 모두 조합했다면 차원당 144개 후보이며, 본문의 제한된 선택 설명과 다르다. 오래된 방법 문단이 남은 것일 수도 있지만, 실제 프로토콜을 현재 문서로는 특정할 수 없다.

원판·구로 상수를 피팅하고 훈련 benchmark로 설정을 고르는 것이 잘못은 아니다. 다만 'benchmark test에 피팅하지 않았다', '상수를 전혀 피팅하지 않았다', '설정 최적화를 하지 않았다'는 서로 다른 주장이다. 이 논문이 뒷받침할 수 있는 것은 실제 분할이 지켜졌을 때 첫 번째 주장이다.

**수정 요청:** 실행한 전체 탐색 범위, 후보별 목적함수, 비교 방법에 적용한 clean/noisy 선택 조건, 고정한 시점, test 평가 횟수, 최종 코드 버전을 통일해 공개한다. 현재 모순은 test leakage의 증거 자체는 아니다.

## 9. Degree=Euler characteristic은 조건부로 해석해야 한다

**분류: 타당한 정리의 적용 범위 및 실험 검증 문제 / 확신 높음**

위치: 본문 7쪽 식 (10); SI 7–8쪽 (S29)의 A1–A3; SI 15쪽 §3.9 및 §3.8 끝부분.

매끄러운 닫힌 zero set, 그 위에서의 transverse spin과 법선의 정렬, 일정한 바깥 경계값 등 조건을 충족하면 degree와 물체 Euler characteristic의 관계는 정당하다. **식 (10) 자체를 일반적으로 틀린 정리라고 지적해서는 안 된다.** [Gottlieb의 원문](https://www.math.purdue.edu/~gottlieb/Papers/ndg.pdf)은 경계 Gauss map의 normal degree와 영역의 Euler characteristic 관계를 설명한다.

다만 SI 15쪽은 깨끗한 실제 nuclei 이미지에서 degree와 digital `{s>0}`의 Euler characteristic이 일치한 비율이 connectivity와 source에 따라 **68–76%**라고 명시한다. 나머지는 가까운 핵이나 작은 구멍에서 대개 1–2 차이가 난다. 따라서 filtering만 고려하면 항상 등식이 성립하는 것처럼 읽히는 표현은 실제 보고 결과보다 강하다.

연속 보간장의 `{s>0}`와 격자점 threshold 집합은 같은 topology를 보장하지 않는다. 정수 degree가 얻어졌다는 사실만으로 디지털 영역과의 일치가 증명되지도 않는다. SI는 porous volume의 준퇴화 tetrahedron에 대해 interpolation regularity 검사가 필요하다고 적지만, 그 검사의 실제 결과를 분명하게 제시할 필요가 있다.

**수정 요청:** 이론의 충분조건, 연속 보간장의 영역, 디지털 connectivity에 따른 영역을 구분하고, 실제 이미지의 불일치율을 본문에 포함한다. 보간 후 normalization이 정의되지 않는 zero crossing이 없는지도 확인한다.

## 10. 추가로 확인하거나 표현을 낮춰야 할 부분

### 10.1 Rasterization floor는 현재 설명만으로 보편적 절대 하한이 아니다

위치: 본문 6쪽 176–186행, 식 (7); SI 10–11쪽 (S30)–(S31); SI 17쪽 'Rasterization floor'.

동일한 binary raster를 만드는 disk parameter 집합을 반공간의 교집합으로 표현하는 아이디어는 타당하다. 그러나 `δP/P≈1/(2πR²)`의 δ가 구간 폭, 표준편차, 최소최대 오차, 특정 prior 아래의 Bayes risk 중 무엇인지 분명하지 않다. 특정 prior로 consistent set를 샘플링한 불확실성과 모든 estimator가 넘을 수 없는 절대 하한은 같은 명제가 아니다.

`var(P)=c∮κ²ds`도 boundary displacement의 단거리 상관 또는 독립성에 관한 통계 가정이 필요하며, 원고 자체가 이를 가정한다. Pose에 따른 오차 변화는 필연적인 정보 손실뿐 아니라 estimator의 방향 의존성에서도 생긴다. 따라서 pose spread가 전체 오차의 상당 부분을 설명한다는 사실만으로 '남은 오차는 readout의 결함이 전혀 아니다'라고 결론 낼 수 없다.

**수정 요청:** 손실함수·prior·평균을 명시하고, 식 (7)의 계수를 근사/경험 법칙으로 표시하거나 실제 하한 정리를 제시한다. 가장 좋은 추정기와의 거리 및 개선 가능성을 별도로 논의한다.

### 10.2 '놓친 핵 2–3%'는 instance 검출 recall이 아니다

위치: 본문 8쪽 256–264행 및 11쪽 375–376행; SI 15쪽 §3.9와 Table 3.

여기서 missed nucleus는 예측 객체와 한 픽셀도 겹치지 않는 주석 핵이다. 일대일 matching을 하지 않으므로 예측한 하나의 큰 객체가 핵 10개를 덮으면 missed=0이 될 수 있다. 2–3% missed를 97–98% 핵 검출 성능으로 읽으면 안 된다. Count MARE 15–17%와 overlap coverage 지표는 구분해야 한다.

주석 핵을 2픽셀 이내에서 합친 뒤의 작은 median error도 원래 instance counting task와는 다른 목표에 대한 결과다. 저자가 touching nuclei 분리 실패를 인정하므로 수치 자체보다 해석의 문제다. 또한 'as accurately'라는 표현은 현재 수치의 근접성을 기술하는 수준이며, paired interval이나 equivalence margin 없이 통계적 동등성이 증명된 것은 아니다.

### 10.3 곡률 보정식은 대칭이 유일하게 정한 법칙이 아니라 피팅한 근사다

위치: SI 4–5쪽 (S16)–(S18); 본문 4쪽 112–119행.

격자의 C4v/Oh 대칭은 연속 회전 대칭보다 약하다. 방향과 곡률의 결합항을 허용하고, 3D에서는 평균곡률 외에 Gaussian curvature도 독립적인 정보를 가진다. 원판과 구에 피팅한 식이 다른 도형으로 잘 전이됐다는 결과는 의미 있지만, 대칭만으로 그 함수형과 계수가 고유하게 도출됐다는 뜻은 아니다.

### 10.4 격자 간격 a를 복원할 때 chiral 항의 차원을 확인해야 한다

위치: 본문 식 (2), SI 식 (S7), SI 1쪽 G 정의.

정의가 `(s[i+1]-s[i-1])/2`이므로 continuum에서 `Gs≈a∇s`다. 물리적 좌표 u를 사용하고 J,h,D를 같은 단위의 결합으로 정의했다면 chiral 항은 `cDa sinθ cosθ θ'`가 되어야 한다. 현재 `Ja²θ''`와 나란히 쓴 `cD sinθ cosθ θ'`에는 a가 보이지 않는다. 격자 단위 a=1로 계산했다면 수치에는 영향이 없을 수 있으나, 좌표와 D의 단위를 명시해야 한다.

## 신뢰할 수 있는 부분과 판단의 한계

- 전체 결합행렬은 D≠0에서 비대칭이다. S6의 분해 오류가 이 사실을 없애지는 않는다.
- 적절한 정칙성 아래의 coarea identity는 맞다. 이를 실제 원래 경계 길이와 연결하려면 포화, 중심 정렬, 격자 및 곡률 오차 조건이 추가로 필요하다.
- 복소 order parameter의 위상이 두 배의 director angle이므로 반정수 charge가 생긴다는 설명은 타당하다.
- Degree와 Euler characteristic의 연결은 조건부로 타당하다. 그 조건이 모든 실제 이미지에 자동으로 만족되는 것은 아니다.
- 독립 test에서 원판과 구를 제외한 수치도 제시한 것은 단순 family 재사용 우려를 줄인다. 현재 확인한 방법 기술의 모순만으로 데이터 누출이나 수치 조작을 주장할 근거는 없다.
- 비교 결과가 작은 synthetic 도형, 특정 잡음 모델 및 작은 훈련 분할에서 나왔다는 적용 범위를 유지해야 한다. 광범위한 실제 영상 성능으로 확대하려면 추가 검증이 필요하다.

참고로 Gaussian random-field 결함 통계는 underlying correlation function에 의존한다. `1/(4πσ²)`는 원고 SI처럼 짧은 상관길이와 적절한 등방·무질서 극한을 명시할 때 해석해야 한다. 관련 1차 문헌은 [M. R. Dennis, 2003](https://arxiv.org/abs/math-ph/0302024)이다.

## 저자에게 먼저 요청할 수정·검증

1. S6의 부호/표기, nonreciprocity signature 설명, S15의 계수를 정정한다.
2. Ising 근사와 정확한 scalar update를 구분하고, 첫 단계 잡음 제거 설명을 실제 초기화에 맞춘다.
3. 결함 core 및 소멸 법칙을 유도한 초기장·진폭·경계 조건을 본문에 명시한다.
4. 식 (6)의 수렴 주장을 국소 결과로 제한하고, 동기식 주기의 가능성 및 wall stability를 점검한다.
5. 본문과 SI의 설정 탐색·피팅·검증 프로토콜을 실제 실행 코드와 일치시킨다.
6. Grayscale source와 threshold stack의 관계를 비선형 generator를 고려하여 다시 서술한다.
7. 실제 이미지에서 degree와 digital Euler characteristic이 다른 경우 및 보간 정칙성 검사를 본문에 보고한다.

## 독립 계산 자료

같은 폴더의 `pbgia_validation_checks.py`는 S6의 대칭성, S15의 구 반례, 고립 픽셀의 첫 단계, checkerboard의 2주기, source 평균과 정규화의 비가환성, 다른 결함쌍 소멸 비율을 확인한다. 모든 assert가 통과했다. 결과는 `pbgia_validation_results.json`에 저장했다. 이 코드는 저자 구현의 재현 코드가 아니라, 해당 문장들의 일반성을 검증하는 작은 독립 계산이다.
