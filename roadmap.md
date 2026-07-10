

# 🗺️ BẢN THIẾT KẾ CHI TIẾT: LỘ TRÌNH MACHINE LEARNING CHO SOFTWARE ENGINEER

> **Nguyên tắc cốt lõi:** Học xong phần nào → code bài tập ngay, không học lý thuyết thuần. Làm project rồi thiếu gì học nấy. Đối với một Software Engineer, code chạy và tiêu chí nghiệm thu (Definition of Done) là thước đo duy nhất.

---

## Giai đoạn 1 — Nền tảng toán & Thống kê máy tính

### 1.1 Đại số tuyến tính (Linear Algebra)

* **Chi tiết các khái niệm cần học:**
* **Vector & Ma trận (Matrix):** Cách biểu diễn mảng 1 chiều, đa chiều trong toán học; kích thước (Shape/Dimension), phép chuyển vị (Transpose).
* **Các phép toán:** Cộng/trừ vector, Nhân vô hướng (Dot Product), Nhân ma trận (Matrix Multiplication - điều kiện về kích thước giữa hai ma trận $A_{m \times n} \times B_{n \times p}$).
* **Khái niệm nâng cao:** Ma trận nghịch đảo (Inverse Matrix), Định thức (Determinant), Giá trị riêng & Vector riêng (Eigenvalues & Eigenvectors).


* **💡 Ý nghĩa trong ML sau này:**
* Mọi dữ liệu đầu vào (ảnh, text, bảng) đều được ép về Ma trận. Phép nhân ma trận chính là phép toán chiếm 99% tài nguyên tính toán của GPU khi chạy Deep Learning.
* Dot Product là cốt lõi của tính toán độ tương đồng (Cosine Similarity) trong Vector Search/RAG.
* Eigenvector/Eigenvalue là nền tảng để giảm chiều dữ liệu (Thuật toán PCA), nén hàng nghìn thuộc tính nhiễu thành vài thuộc tính quan trọng nhất.



### 1.2 Xác suất & Thống kê (Probability & Statistics)

* **Chi tiết các khái niệm cần học:**
* **Thống kê mô tả:** Kỳ vọng/Trung bình (Mean - $\mu$), Trung vị (Median), Phương sai (Variance - $\sigma^2$), Độ lệch chuẩn (Standard Deviation - $\sigma$).
* **Phân phối xác suất (Probability Distributions):** Phân phối chuẩn (Gaussian/Normal Distribution), Phân phối đồng đều (Uniform), Phân phối Bernoulli/Binomial.
* **Xác suất nâng cao:** Xác suất điều kiện (Conditional Probability), Định lý Bayes ($P(A|B) = \frac{P(B|A)P(A)}{P(B)}$).


* **💡 Ý nghĩa trong ML sau này:**
* Độ lệch chuẩn ($\sigma$) dùng để Chuẩn hóa dữ liệu (Feature Scaling). Nếu không đưa các cột dữ liệu về cùng một phân phối chuẩn, mô hình sẽ bị lệch (ví dụ: cột diện tích $100m^2$ sẽ lấn át cột số phòng ngủ là $3$).
* Định lý Bayes trực tiếp cấu thành thuật toán Naive Bayes phân loại văn bản (Spam filter).
* Mọi đầu ra của mô hình Classification (Phân loại) thực chất là một phân phối xác suất (Ví dụ: 85% là ảnh Chó, 15% là ảnh Mèo).



### 1.3 Giải tích & Tối ưu hóa (Calculus)

* **Chi tiết các khái niệm cần học:**
* **Đạo hàm (Derivative):** Đạo hàm bậc một, ý nghĩa hình học (độ dốc/hướng tăng của hàm số).
* **Đạo hàm riêng (Partial Derivative) & Gradient:** Đạo hàm theo từng biến riêng biệt trong hàm đa biến. Vector Gradient.
* **Quy tắc chuỗi (Chain Rule):** Cách tính đạo hàm của hàm hợp $f(g(x))$.
* **Thuật toán tối ưu:** Cực trị hàm số, Điểm yên ngựa (Saddle point), Gradient Descent (Vòng lặp cập nhật trọng số theo công thức $W = W - \alpha \cdot \nabla L$).


* **💡 Ý nghĩa trong ML sau này:**
* Mô hình AI tự học bằng cách giảm thiểu sai số (Loss function). Muốn giảm sai số, nó phải biết đi theo hướng nào $\rightarrow$ Gradient chính là chiếc la bàn chỉ hướng đó.
* Chain Rule chính là công thức toán học đứng sau thuật toán **Backpropagation (Lan truyền ngược)** giúp các mạng Deep Learning khổng lồ tự động cập nhật hàng tỷ trọng số từ lớp cuối cùng về lớp đầu tiên.



### ✅ BÀI TẬP ĐẦU RA GIAI ĐOẠN 1

* **Bài 1 — Tính thống kê từ dataset CSV bằng Python thuần:**
* *Yêu cầu:* Không dùng Pandas/NumPy. Đọc file CSV chứa dữ liệu nhà đất, tự viết vòng lặp tính Mean, Variance, Standard Deviation của cột giá nhà, và tính hệ số tương quan Pearson giữa diện tích và giá nhà.
* *Tiêu chí nghiệm thu:* Kết quả tính toán bằng code thuần phải khớp chính xác với công thức toán học gốc. Hiểu cách dữ liệu dạng bảng biến thành các Vector độc lập trong bộ nhớ mã nguồn.


* **Bài 2 — Tự lập trình và Visualize Gradient Descent 2D:**
* *Yêu cầu:* Định nghĩa hàm Loss $y = (x-3)^2$. Viết vòng lặp Gradient Descent bằng Python thuần để tự tìm giá trị $x$ tối ưu sao cho Loss tiến về 0. Dùng Matplotlib vẽ đường cong Loss và các chấm đỏ thể hiện bước nhảy hội tụ về đáy $x=3$.
* *Tiêu chí nghiệm thu:* Thử nghiệm thay đổi `learning_rate` ($\alpha$). Chứng minh được nếu đặt $\alpha$ quá lớn, đồ thị sẽ bị bùng nổ (văng ra ngoài); đặt quá nhỏ, mô hình chạy cực kỳ chậm mới tới đáy.



---

## Giai đoạn 2 — Python cho Data Science & ML

### 2.1 NumPy (Numerical Python)

* **Chi tiết các khái niệm cần học:**
* Cấu trúc `ndarray`, kiểu dữ liệu (dtype), thuộc tính `shape` và `ndim`.
* Kỹ thuật chỉ mục nâng cao (Slicing, Boolean Indexing, Fancy Indexing).
* **Broadcasting:** Quy tắc tự động mở rộng kích thước mảng khi thực hiện phép toán giữa các mảng lệch shape.
* Các hàm toán học tích hợp sẵn: `np.dot()`, `np.matmul()`, `np.sum()`, `np.mean()`, `axis=0` vs `axis=1`.


* **💡 Ý nghĩa trong ML sau này:**
* Vòng lặp `for` trong Python thuần cực kỳ chậm. NumPy viết bằng C dưới nền, sử dụng cơ chế tính toán song song vector hóa (Vectorization). Bạn cần thành thạo NumPy để xử lý tiền dữ liệu thô, cắt/gọt ma trận đặc trưng trước khi nạp vào model.



### 2.2 Pandas (Data Manipulation)

* **Chi tiết các khái niệm cần học:**
* Cấu trúc `Series` và `DataFrame`.
* Đọc/Ghi dữ liệu (`read_csv`, `read_json`, `to_excel`).
* Thao tác dòng/cột (`loc`, `iloc`, `drop`, `rename`).
* Xử lý dữ liệu khuyết thiếu (Missing Data): `isnull()`, `dropna()`, `fillna()`.
* Biến đổi dữ liệu chuyên sâu: `groupby()`, `merge()`, `join()`, `apply()` (Chạy hàm custom trên từng dòng).


* **💡 Ý nghĩa trong ML sau này:**
* Đây là công cụ làm sạch dữ liệu (Data Cleaning). Dữ liệu thực tế luôn bẩn (thiếu số liệu, sai định dạng). Pandas giúp bạn dọn dẹp, biến đổi dữ liệu thô thành một bảng ma trận sạch sẽ sẵn sàng cho việc huấn luyện.



### 2.3 Matplotlib & Seaborn (Data Visualization)

* **Chi tiết các khái niệm cần học:**
* **Matplotlib:** Cấu trúc Figure và Axes, các đồ thị cơ bản (`plt.plot()`, `plt.scatter()`, `plt.bar()`).
* **Seaborn:** Đồ thị phân phối (`histplot`, `kdeplot`), Đồ thị mối quan hệ (`pairplot`), Ma trận tương quan (`heatmap`).


* **💡 Ý nghĩa trong ML sau này:**
* Giúp bạn làm **EDA (Exploratory Data Analysis)**. Nhìn vào Heatmap để biết cột nào tương quan mạnh với nhãn để giữ lại, vẽ Boxplot để tìm phần tử bất thường (Outlier) nhằm loại bỏ để tránh làm nhiễu mô hình.



### ✅ BÀI TẬP ĐẦU RA GIAI ĐOẠN 2

* **Bài 1 — EDA (Exploratory Data Analysis) Dataset Nhà đất thực tế:**
* *Yêu cầu:* Tải dataset [Kaggle House Prices](https://www.kaggle.com/c/house-prices-advanced-regression-techniques). Dùng Pandas xử lý các cột bị thiếu dữ liệu (ví dụ: điền giá trị trung vị vào cột số phòng bị thiếu).
* *Tiêu chí nghiệm thu:* Xuất ra được một Ma trận tương quan (Correlation Heatmap) để chỉ ra 5 thuộc tính ảnh hưởng lớn nhất đến giá nhà; Vẽ đồ thị phân phối (Distribution Plot) của giá nhà để xem nó có tuân theo Phân phối chuẩn hay không nhằm đưa ra chiến lược chuẩn hóa.



---

## Giai đoạn 3 — Machine Learning Cổ Điển (Classical ML)

### 3.1 Supervised Learning — Hồi quy (Regression)

* **Chi tiết các khái niệm cần học:**
* **Linear Regression:** Phương trình hồi quy, giả định của hồi quy tuyến tính, phương pháp bình phương tối thiểu (OLS).
* **Regularization (Chống quá khớp):** L1 Regularization (**Lasso** - có khả năng triệt tiêu các đặc trưng không quan trọng về $0$), L2 Regularization (**Ridge** - thu nhỏ trọng số để tránh phụ thuộc quá mức vào 1 biến), **ElasticNet** (Kết hợp cả hai).


* **💡 Ý nghĩa trong ML sau này:**
* Là bài toán dự đoán số lượng liên tục. Dùng để làm baseline (mô hình nền móng so sánh cơ bản) cho mọi bài toán dự đoán số học. Tư duy Regularization (phạt trọng số lớn) được dùng lại y hệt trong Deep Learning (gọi là Weight Decay).



### 3.2 Supervised Learning — Phân loại (Classification)

* **Chi tiết các khái niệm cần học:**
* **Logistic Regression:** Bản chất là phân loại nhị phân, hàm kích hoạt Sigmoid, hàm mất mát Binary Cross-Entropy.
* **Decision Tree:** Tiêu chí phân tách dữ liệu (Gini Impurity, Information Gain / Entropy), hiện tượng overfitting của cây.
* **Random Forest & Ensemble Learning:** Tư duy gộp mô hình (Bagging). Cách hoạt động của nhiều cây quyết định hoạt động độc lập và bầu chọn số đông.
* **Support Vector Machine (SVM):** Khái niệm đường biên phân tách tối đa (Maximum Margin Hyperplane), Kernel Trick để biến đổi dữ liệu phi tuyến tính thành tuyến tính trong không gian nhiều chiều hơn.


* **💡 Ý nghĩa trong ML sau này:**
* Giải quyết bài toán phân loại nhãn. Hàm Sigmoid và Cross-Entropy toán học của Logistic Regression chính là nền móng cấu thành nên tầng đầu ra của các mạng Neural Network phân loại sau này.



### 3.3 Unsupervised Learning (Học không giám sát)

* **Chi tiết các khái niệm cần học:**
* **K-Means Clustering:** Thuật toán phân cụm dựa trên khoảng cách Euclid, cách chọn số cụm tối ưu $K$ (Elbow Method).
* **Principal Component Analysis (PCA):** Thuật toán giảm chiều dữ liệu bằng cách chiếu ma trận lên các trục phương sai lớn nhất.


* **💡 Ý nghĩa trong ML sau này:**
* Dùng khi dữ liệu không có nhãn sẵn. PCA cực kỳ quan trọng khi xử lý Embedding độ chiều cao (ví dụ vector 1536 chiều của OpenAI nén xuống 2D/3D để vẽ lên đồ thị xem các tài liệu nào đang nằm gần nhau).



### 3.4 Đánh giá mô hình & Kỹ thuật nâng cao (Model Evaluation & Validation)

* **Chi tiết các khái niệm cần học:**
* **Data Splitting:** Train / Validation / Test sets. Tại sao tuyệt đối không được chạm vào Test set trong lúc train.
* **Cross-Validation:** K-Fold Cross Validation để đánh giá mô hình khách quan khi tập dữ liệu nhỏ.
* **Định lý Bias-Variance Tradeoff:** Hiện tượng Underfitting (High Bias) vs Overfitting (High Variance).
* **Metrics cho Regression:** MAE, MSE, RMSE, R-squared ($R^2$).
* **Metrics cho Classification:** Confusion Matrix (TP, FP, TN, FN), Accuracy, Precision, Recall, F1-Score, ROC Curve & AUC.



### 3.5 Thực chiến Scikit-learn

* **Chi tiết các khái niệm cần học:**
* Design Pattern của Sklearn: Khởi tạo $\rightarrow$ `.fit()` $\rightarrow$ `.transform()` hoặc `.predict()`.
* **Sklearn Pipelines:** Đóng gói các bước tiền xử lý dữ liệu (`StandardScaler`, `OneHotEncoder`) chung với Model thành một luồng duy nhất để tránh rò rỉ dữ liệu (Data Leakage).
* **Hyperparameter Tuning:** `GridSearchCV` (Tìm kiếm vét cạn tất cả các tổ hợp tham số) và `RandomizedSearchCV`.


* **💡 Ý nghĩa trong ML sau này:**
* Thư viện công nghiệp chuẩn cho ML truyền thống. Đóng gói Pipeline giúp code sạch, dễ viết API bằng FastAPI ở giai đoạn production mà không lo lệch định dạng data đầu vào.



### ✅ BÀI TẬP ĐẦU RA GIAI ĐOẠN 3

* **Bài 1 — 🏠 End-to-End Pipeline Dự đoán giá nhà:**
* *Yêu cầu:* Dùng dataset Kaggle House Prices. Thiết lập một `sklearn.pipeline.Pipeline` tự động: Điền dữ liệu thiếu $\rightarrow$ Chuẩn hóa dữ liệu bằng `StandardScaler` $\rightarrow$ Train qua `LinearRegression` và `RandomForestRegressor`. Dùng `GridSearchCV` để tối ưu các tham số của cây.
* *Tiêu chí nghiệm thu:* Xuất ra báo cáo so sánh chỉ số RMSE giữa các mô hình. Đóng gói thành công mô hình ra file định dạng vật lý `.joblib` hoặc `.pkl`.


* **Bài 2 — 📧 Bộ lọc tin nhắn Email/SMS Spam:**
* *Yêu cầu:* Dataset [SMS Spam Collection](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset). Dùng `TfidfVectorizer` biến text thành số. Train mô hình `LogisticRegression` và `RandomForestClassifier`.
* *Tiêu chí nghiệm thu:* Xuất ra **Confusion Matrix**, mô hình phải đạt chỉ số **F1-Score > 90%** trên tập Test. Viết một hàm nhận vào một đoạn String văn bản thô bất kỳ $\rightarrow$ Trả ra kết quả: `Spam` hoặc `Legit` kèm theo mức độ tự tin (Confidence score trích xuất từ hàm `predict_proba`).


* **Bài 3 — 🌸 Phân loại hoa Iris (Warming up):**
* *Yêu cầu:* Làm quen với luồng chuẩn của Sklearn trên tập dữ liệu hoàn hảo. Chia train/test, fit model, xuất Accuracy.


* **Bài 4 — 👥 Phân nhóm khách hàng không nhãn:**
* *Yêu cầu:* Dataset [Mall Customer Segmentation](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python). Dùng K-Means để phân cụm khách hàng dựa trên thu nhập và mức độ chi tiêu. Dùng phương pháp Elbow để giải thích tại sao chọn số cụm $K$ đó.
* *Tiêu chí nghiệm thu:* Dùng PCA nén dữ liệu về 2 chiều và vẽ đồ thị scatter màu sắc phân biệt rõ ràng các cụm khách hàng trên không gian 2D.



---

## Giai đoạn 4 — Deep Learning (Học Sâu)

### 4.1 Cơ chế Mạng Neural & Kỹ thuật huấn luyện

* **Chi tiết các khái niệm cần học:**
* **Kiến trúc mạng:** Lớp đầu vào (Input layer), lớp ẩn (Hidden layers), lớp đầu ra (Output layer). Khái niệm Perceptron và Multi-Layer Perceptron (MLP).
* **Hàm kích hoạt (Activation Functions):** ReLU, LeakyReLU, Sigmoid, Tanh, Softmax. Tại sao mạng cần hàm phi tuyến tính?
* **Hàm mất mát (Loss Functions):** MSE (cho hồi quy), Cross-Entropy Loss (cho phân loại nhiều lớp).
* **Bộ tối ưu hóa (Optimizers):** SGD, Momentum, RMSprop, **Adam** (Cơ chế tự điều chỉnh learning rate theo thời gian).
* **Hiện tượng Vanishing/Exploding Gradient:** Đạo hàm bị triệt tiêu về $0$ hoặc bùng nổ vô tận khi mạng quá sâu.
* **Kỹ thuật Regularization trong Deep Learning:** Dropout (Tắt ngẫu nhiên các neural khi train), Early Stopping (Dừng train khi loss tập Validation có dấu hiệu tăng lại).


* **💡 Ý nghĩa trong ML sau này:**
* Hiểu cơ chế vận hành bên dưới của mọi mô hình AI hiện đại. Nếu bạn không hiểu Adam hay Learning Rate Scheduler hoạt động thế nào, bạn sẽ bất lực khi model train mãi không hội tụ (Loss không giảm) hoặc bị văng lỗi `NaN`.



### 4.2 Lập trình mạng với PyTorch

* **Chi tiết các khái niệm cần học:**
* Cấu trúc dữ liệu **Tensor** (Ma trận chạy trên GPU) và cách di chuyển dữ liệu (`.to('cuda')` hoặc `.to('mps')`).
* Cơ chế tự động tính đạo hàm: **Autograd** (`loss.backward()`).
* Xây dựng kiến trúc bằng cách kế thừa `torch.nn.Module`.
* Viết cấu trúc vòng lặp Training Loop thuần túy: Duyệt qua Epoch $\rightarrow$ Xóa gradient (`optimizer.zero_grad()`) $\rightarrow$ Forward pass $\rightarrow$ Tính Loss $\rightarrow$ Backward pass $\rightarrow$ Cập nhật trọng số (`optimizer.step()`).
* Quản lý dữ liệu lớn với `Dataset` và `DataLoader` (Cơ chế Batching, Shuffling dữ liệu).


* **💡 Ý nghĩa trong ML sau này:**
* PyTorch là framework nghiên cứu và triển khai AI số 1 thế giới hiện nay. Việc tự viết training loop giúp bạn làm chủ luồng dữ liệu, tạo bàn đạp để tự viết script Fine-tune hoặc Custom Layer cho LLM sau này mà không phụ thuộc vào các thư viện "mỳ ăn liền".



### 4.3 Mạng tích chập CNN (Computer Vision)

* **Chi tiết các khái niệm cần học:**
* **Convolutional Layer:** Bộ lọc (Kernel/Filter), Bước nhảy (Stride), Đệm (Padding), Bản đồ đặc trưng (Feature Maps).
* **Pooling Layer:** Max Pooling, Average Pooling (Giảm kích thước không gian để giảm tính toán).
* **Kiến trúc kinh đoán:** Sơ đồ luồng dữ liệu từ Conv $\rightarrow$ ReLU $\rightarrow$ Pool $\rightarrow$ Flatten $\rightarrow$ Dense Layer.


* **💡 Ý nghĩa trong ML sau này:**
* Nền tảng của xử lý hình ảnh. Convolution giúp trích xuất các thuộc tính không gian của ảnh (cạnh, đường nét) bất kể vật thể nằm ở góc nào trong ảnh.



### 4.4 Kỹ thuật Transfer Learning

* **Chi tiết các khái niệm cần học:**
* Khái niệm **Pretrained Models** (Mô hình đã được huấn luyện trên hàng triệu ảnh ImageNet).
* Chiến lược Fine-tuning: **Feature Extraction** (Đóng băng toàn bộ các lớp cũ, chỉ train lớp phân loại cuối cùng) và **Fine-tuning toàn bộ** (Mở băng với learning rate cực nhỏ).


* **💡 Ý nghĩa trong ML sau này:**
* SWE không bao giờ tự xây và train mạng vision từ đầu vì tốn hàng tỷ đồng tiền điện và phần cứng. Bạn sẽ lấy ResNet, MobileNet, EfficientNet có sẵn về để làm ứng dụng riêng cho công ty trong vòng 15 phút.



### 4.5 Mạng chuỗi & Nền tảng Transformer (RNN to Transformer)

* **Chi tiết các khái niệm cần học:**
* **Dữ liệu dạng chuỗi (Sequential Data):** Bản chất của Text và Time-series (Dữ liệu phụ thuộc vào thời gian/thứ tự).
* **RNN & LSTM:** Ý nghĩa của bộ nhớ trong mạng (Hidden state) và tại sao nó bị thay thế.
* **Kiến trúc Transformer:** Cơ chế **Self-Attention** (Tự chú ý - giúp các từ trong câu tự tính toán mức độ liên quan đến nhau trực tiếp mà không cần duyệt tuần tự từng từ).
* Cấu trúc **Encoder-only** (như BERT - hiểu ngữ cảnh) và **Decoder-only** (như GPT - sinh văn bản tự hồi quy).


* **💡 Ý nghĩa trong ML sau này:**
* Đây là bước đệm trực tiếp để bạn bước vào kỷ nguyên GenAI. Bạn buộc phải hiểu Self-Attention để biết tại sao LLM lại hiểu được ngữ cảnh phức tạp và tại sao context-window lớn lại ngốn nhiều RAM GPU đến vậy.



### ✅ BÀI TẬP ĐẦU RA GIAI ĐOẠN 4

* **Bài 1 — 🔢 Nhận diện chữ số viết tay (MNIST) từ số 0:**
* *Yêu cầu:* Tự viết một cấu trúc mạng CNN bằng PyTorch thuần (`nn.Module`), tự viết DataLoader và vòng lặp Training Loop (Không dùng các thư viện wrapper ăn liền như Lightning).
* *Tiêu chí nghiệm thu:* Mô hình hội tụ và đạt độ chính xác **Accuracy > 98%** trên tập test sau vài epoch. Khởi tạo và chạy được mượt mà trên GPU (Cuda hoặc Mps).


* **Bài 2 — 🐱🐶 Phân loại chó/mèo bằng Transfer Learning:**
* *Yêu cầu:* Dùng dataset Kaggle Dogs vs Cats. Load mô hình `ResNet50` đã được train sẵn từ `torchvision.models`. Đóng băng toàn bộ các layer phía trước, thay thế layer cuối cùng (`model.fc`) thành một Linear layer phân loại 2 lớp Chó/Mèo.
* *Tiêu chí nghiệm thu:* Đo lường và vẽ biểu đồ Loss/Accuracy của cả tập Train và Validation qua từng Epoch để chứng minh mô hình hội tụ ổn định và không bị Overfitting.


* **Bài 3 — 😊 Phân tích cảm xúc IMDB Movie Reviews với BERT:**
* *Yêu cầu:* Sử dụng thư viện HuggingFace `transformers`. Load mô hình `bert-base-uncased`. Viết script chuẩn bị dữ liệu bằng BERT Tokenizer và tiến hành fine-tune (huấn luyện bổ sung) trên dataset IMDB.
* *Tiêu chí nghiệm thu:* Hàm nhận vào một câu review phim bất kỳ bằng tiếng Anh $\rightarrow$ Xuất ra nhãn `Positive` hoặc `Negative` kèm xác suất phần trăm cụ thể.


* **Bài 4 — 🚗 Hệ thống nhận diện biển số xe (Project tổng hợp Vision):**
* *Yêu cầu:* Sử dụng thư viện `ultralytics` chạy mô hình YOLOv8 để nhận diện vị trí (Bounding Box) của biển số xe từ một ảnh chụp ô tô thô. Cắt phần ảnh chứa biển số đó ra (Image Cropping) rồi nạp vào một thư viện OCR (như EasyOCR hoặc Tesseract) để đọc ra chuỗi ký tự text của biển số.
* *Tiêu chí nghiệm thu:* Tạo ra một script Python nhận đầu vào là đường dẫn ảnh ô tô, đầu ra in thẳng cấu trúc JSON chuẩn: `{"license_plate": "30A-12345", "confidence": 0.92}`.



---

## Giai đoạn 5 — Chuyên sâu NLP & Hệ Thống Mô Hiện Đại (LLM / RAG)

### 5.1 Embeddings & Vector Databases

* **Chi tiết các khái niệm cần học:**
* **Dense Vectors:** Cách chuyển câu văn thành mảng số thực cố định mang ý nghĩa ngữ nghĩa (Semantics).
* **Thuật toán đo khoảng cách:** Cosine Similarity, L2 Distance (Euclidean), Dot Product. Khi nào dùng cái nào?
* **Index trong Vector DB:** Thuật toán tìm kiếm láng giềng gần nhất xấp xỉ (ANN - Approximate Nearest Neighbor) như HNSW, IVF.
* Thao tác với thư viện local: `FAISS` và hệ quản trị Vector DB: `pgvector` (Tích hợp Postgres) hoặc `Qdrant`.


* **💡 Ý nghĩa trong ML sau này:**
* Trực tiếp cấu thành hệ thống tìm kiếm ngữ nghĩa (Semantic Search). Thay vì tìm kiếm theo từ khóa (Keyword match) kiểu SQL `LIKE %keyword%` cũ kỹ, Vector Search giúp hệ thống hiểu được ý đồ người dùng kể cả khi họ dùng từ đồng nghĩa.



### 5.2 Kiến trúc RAG nâng cao (Advanced RAG Pipeline)

* **Chi tiết các khái niệm cần học:**
* **Data Ingestion:** Kỹ thuật cắt nhỏ tài liệu (Chunking Strategies: Fixed-size chunking, Semantic chunking), Overlap (độ gối đầu giữa các đoạn để không mất ngữ cảnh).
* **Retrieval:** Hybrid Search (Kết hợp BM25 tìm từ khóa + Vector Search tìm ngữ nghĩa).
* **Post-Processing:** **Reranking** (Sử dụng mô hình Cross-Encoder để tái sắp xếp độ chính xác của các kết quả trả về trước khi nạp vào LLM).


* **💡 Ý nghĩa trong ML sau này:**
* Đây là kiến trúc thương mại phổ biến nhất hiện nay để giải quyết vấn đề "ảo tưởng" (Hallucination) của LLM. Nó giúp đưa dữ liệu nội bộ của doanh nghiệp (ví dụ: cẩm nang hướng dẫn lắp đặt thiết bị smart home) vào LLM mà không cần train lại model.



### 5.3 Fine-tuning LLM hiệu quả (PEFT / LoRA)

* **Chi tiết các khái niệm cần học:**
* **Full Fine-tuning vs Parameter-Efficient Fine-Tuning (PEFT):** Tại sao full fine-tuning LLM là bất khả thi với phần cứng cá nhân.
* **Thuật toán LoRA (Low-Rank Adaptation):** Bản chất toán học là đóng băng trọng số gốc của LLM, chèn vào 2 ma trận phụ có kích thước nhỏ hơn rất nhiều ($A$ và $B$) để học sự thay đổi (Delta $\Delta W = A \times B$).
* **Quantization:** Kỹ thuật nén trọng số mô hình từ dạng số thực 16-bit (FP16) xuống 8-bit hoặc 4-bit (INT4) để chạy được trên các card đồ họa phổ thông (QLoRA).


* **💡 Ý nghĩa trong ML sau này:**
* Giúp bạn làm chủ các mô hình mã nguồn mở (như Llama 3, Mistral, Qwen). Bạn có thể dạy cho một mô hình open-source hiểu được văn phong, định dạng JSON output cố định hoặc các thuật ngữ chuyên ngành hẹp của doanh nghiệp với chi phí phần cứng tối thiểu.



### 5.4 LLM & RAG Evaluation (Đánh giá chất lượng GenAI)

* **Chi tiết các khái niệm cần học:**
* Khung đánh giá **Ragas** / **TruLens**.
* Các chỉ số đo lường Retrieval: **Context Precision** (Các đoạn văn lấy ra có đúng trọng tâm không), **Context Recall** (Đoạn văn lấy ra có đủ thông tin để trả lời không).
* Các chỉ số đo lường Generation: **Faithfulness** (Câu trả lời của LLM có hoàn toàn dựa trên ngữ cảnh được cung cấp không - check lỗi bốc phét), **Answer Relevance** (Câu trả lời có đúng câu hỏi không).


* **💡 Ý nghĩa trong ML sau này:**
* Trong các ứng dụng chatbot thực tế, bạn không thể dùng mắt để đọc hàng nghìn câu trả lời mỗi ngày xem nó có tốt không. Bạn cần một hệ thống tự động đánh giá (LLM-as-a-judge) để chấm điểm chất lượng hệ thống sau mỗi lần bạn thay đổi Prompt hoặc thay đổi thuật toán Chunking.



### ✅ BÀI TẬP ĐẦU RA GIAI ĐOẠN 5

* **Bài 1 — 🎬 Hệ thống gợi ý phim (Recommendation System):**
* *Yêu cầu:* Dataset [MovieLens](https://grouplens.org/datasets/movielens/). Sử dụng mô hình Embedding biến đổi mô tả phim thành vector. Lưu trữ vào thư viện `FAISS`.
* *Tiêu chí nghiệm thu:* Viết hàm nhận vào tên một bộ phim $\rightarrow$ Thực hiện tính toán Cosine Similarity trong không gian vector và trả về chính xác top 5 bộ phim có nội dung tương đồng nhất về mặt ngữ nghĩa.


* **Bài 2 — 🔍 Công cụ tìm kiếm ngữ nghĩa nội bộ kết hợp Reranker:**
* *Yêu cầu:* Nạp tập tài liệu dạng văn bản thô. Viết pipeline thực hiện: Cắt chuỗi với overlap 10% $\rightarrow$ Embed bằng bộ mô hình `BGE-M3` $\rightarrow$ Đẩy vào `FAISS`. Khi có câu truy vấn (Query): Lấy ra Top 20 đoạn văn bằng Vector Search $\rightarrow$ Chạy qua mô hình `bge-reranker-large` để lọc lại lấy Top 5 đoạn có điểm số cao nhất.
* *Tiêu chí nghiệm thu:* Chứng minh được bằng ví dụ thực tế: Kết quả sau khi qua Reranker sắp xếp lại các tài liệu có độ liên quan ngữ nghĩa vượt trội, giải quyết được điểm yếu của thuật toán Vector Search thuần túy.


* **Bài 3 — 🏠 Chatbot hỏi đáp thông minh và Đóng gói Production (Project tổng lực):**
* *Yêu cầu:* Kết hợp kết quả từ Bài 2 (Pipeline Rerank dữ liệu tài liệu nội bộ) $\rightarrow$ Nhét Top 5 ngữ cảnh sạch vào Prompt $\rightarrow$ Gọi API của LLM (hoặc chạy mô hình Local qua Ollama) để sinh câu trả lời cuối cùng.
* *SWE Production:* Sử dụng **FastAPI** viết các API endpoint: `/chat` nhận câu hỏi, `/ingest` để nạp tài liệu mới. Đóng gói toàn bộ mã nguồn, thư viện và môi trường vào một **Docker Container**. Viết một script tự động chạy test chấm điểm chất lượng câu trả lời bằng thư viện **Ragas** (Đo lường chỉ số *Faithfulness* và *Answer Relevance*).
* *Tiêu chí nghiệm thu:* Container Docker khởi chạy mượt mà độc lập trên máy, API phản hồi dưới 2 giây, chỉ số đánh giá tự động đạt tiêu chuẩn **Faithfulness > 85%**.

--------------------------------------------------------------------------------------------------------------------------------------------------------------------

🔥 BÀI TẬP HOT NHẤT 2026 

roadmap.md đã phủ khá đầy đủ nền tảng đến LLM/RAG/LoRA ở Giai đoạn 5. Phần dưới đây bổ sung 7 bài tập bám sát các xu hướng đang nóng nhất của 2026: Agentic AI (AI Agent tự hành), Model Context Protocol (MCP — chuẩn kết nối Agent với công cụ, được Anthropic tặng cho Linux Foundation cuối 2025 và giờ có hơn 10.000 server công khai), Reasoning Model (mô hình biết "suy luận" kiểu o1/DeepSeek-R1), và AI Agent Security. Đây đều là các mảng mà nhà tuyển dụng đang tìm kiếm nhiều nhất hiện nay, đi xa hơn phần lý thuyết RAG/LoRA đã có trong roadmap gốc.


💡 Gợi ý thứ tự làm: Bài 1 → 2 → 3 trước (xây nền Agent + công cụ + fine-tune), sau đó chọn 1-2 trong các bài thi Kaggle (4, 5, 6) để cọ xát thực chiến, cuối cùng làm Bài 7 để tổng hợp thành 1 project portfolio hoàn chỉnh.




✅ Bài 1 — 🤖 Xây AI Agent đầu tiên (Think → Act → Observe)


Vì sao hot 2026: Agentic AI là xu hướng số 1 của năm — AI không còn chỉ trả lời câu hỏi mà tự lên kế hoạch nhiều bước, gọi công cụ, và hành động gần như độc lập. Đây là kỹ năng nền tảng trước khi học mọi thứ về Agent phía sau.
Yêu cầu / Cách làm chi tiết:

Tạo tài khoản Hugging Face (miễn phí) và đăng ký khóa AI Agents Course.
Học Unit 1: hiểu vòng lặp cốt lõi của mọi Agent — Think (suy nghĩ) → Act (gọi tool) → Observe (quan sát kết quả) → lặp lại.
Dùng thư viện smolagents (do Hugging Face phát triển) viết một Agent tên "Alfred" thực hiện một tác vụ cụ thể — ví dụ: tra cứu thông tin thời tiết, hoặc tự chọn viết một Agent tra cứu lịch thi/lịch học từ dữ liệu bạn đã scrape trong project TNU Hub.
Publish Agent lên Hugging Face Spaces để chia sẻ.
(Nâng cao) Học tiếp Unit 2 để thử cùng một bài toán với 2 framework khác: LlamaIndex và LangGraph, so sánh độ phức tạp code.



Tiêu chí nghiệm thu: Agent chạy hết một tác vụ nhiều bước mà không cần can thiệp tay; log in ra rõ ràng từng vòng Thought/Action/Observation; vượt qua quiz Unit 1 để lấy chứng chỉ "Fundamentals of Agents".
📚 Link học: https://huggingface.co/learn/agents-course/en/unit0/introduction



✅ Bài 2 — 🔌 Xây MCP Server/Client — chuẩn kết nối Agent 2026


Vì sao hot 2026: Model Context Protocol (MCP) do Anthropic công bố cuối 2024, đến 12/2025 được tặng cho Linux Foundation (đồng sáng lập cùng Block, OpenAI, được Google/Microsoft/AWS/Cloudflare hậu thuẫn) và hiện có hơn 10.000 server công khai. MCP giờ là "chuẩn HTTP" của thế giới AI Agent — học một lần dùng mãi, không lệ thuộc 1 hãng.
Yêu cầu / Cách làm chi tiết:

Đọc quickstart chính thức, cài Python SDK mcp.
Viết một MCP Server mẫu (theo tutorial "weather server") expose 2 tool: get-alerts và get-forecast.
Kết nối server vào Claude Desktop bằng file cấu hình JSON (claude_desktop_config.json).
Dùng MCP Inspector (npx @modelcontextprotocol/inspector ...) để debug trực tiếp request/response giữa client-server.
Bài tập nâng cao gắn với TNU Hub: viết một MCP server custom expose tool get_schedule(student_id) đọc dữ liệu lịch học bạn đã scrape từ cổng ICTU, để một AI Agent (Claude Desktop hoặc Agent tự viết ở Bài 1) có thể tự trả lời câu "Tuần này em có môn gì, phòng nào?" mà không cần bạn viết logic if-else thủ công.



Tiêu chí nghiệm thu: Server chạy ổn định qua STDIO; Claude Desktop hiển thị đúng danh sách tool; gọi tool trả về dữ liệu chính xác; dùng MCP Inspector kiểm tra được payload JSON-RPC qua lại.
📚 Link học:

Quickstart chính thức: https://modelcontextprotocol.io/docs/develop/build-server
Khóa học có video (hợp tác với Anthropic): https://www.deeplearning.ai/courses/mcp-build-rich-context-ai-apps-with-anthropic






✅ Bài 3 — ⚡ Fine-tune LLM mã nguồn mở bằng LoRA/QLoRA với Unsloth (free trên Colab)


Vì sao hot 2026: Đây là bản nâng cấp thực chiến cho phần PEFT/LoRA đã có ở Giai đoạn 5.3 trong roadmap.md. Unsloth là công cụ được cộng đồng dùng nhiều nhất 2026 để fine-tune vì nhanh gấp 2 lần, tốn ít VRAM hơn 70% so với cách viết tay bằng HuggingFace Trainer thuần — chạy vừa GPU T4 miễn phí của Colab.
Yêu cầu / Cách làm chi tiết:

Mở một trong các Colab notebook miễn phí của Unsloth (gợi ý model nhẹ: Llama 3.2 (3B) hoặc Qwen3 (4B) nếu máy/Colab yếu).
Tự chuẩn bị 1 dataset instruction nhỏ (100–500 mẫu, định dạng ShareGPT/Alpaca) bằng tiếng Việt — ví dụ: bộ câu hỏi-đáp thường gặp của sinh viên ICTU/TNU (quy chế học vụ, cách xem điểm, cách đăng ký môn...) để sau này có thể tích hợp làm chatbot hỗ trợ trong TNU Hub.
Load model ở chế độ 4-bit, gắn LoRA adapter (r=16), train bằng SFTTrainer của thư viện trl.
Xuất model đã fine-tune sang định dạng GGUF, chạy thử local bằng Ollama.



Tiêu chí nghiệm thu: Model sau fine-tune trả lời đúng phong cách/định dạng mong muốn trên bộ câu hỏi test riêng (không có trong tập train); có biểu đồ loss giảm dần qua các step; chạy được offline qua Ollama.
📚 Link học: https://unsloth.ai/docs/get-started/unsloth-notebooks



✅ Bài 4 — 🏆 Kaggle: LLM Classification Finetuning (Chatbot Arena)


Vì sao hot 2026: Cuộc thi Kaggle dạng "Getting Started" đang diễn ra, dùng dữ liệu thật từ Chatbot Arena — dự đoán con người sẽ thích câu trả lời nào giữa 2 LLM. Đây chính là kỹ năng lõi đứng sau Reward Model / RLHF — thứ dùng để huấn luyện các LLM hiện đại.
Yêu cầu / Cách làm chi tiết:

Tải dataset gồm prompt, response_a, response_b và nhãn người thắng (winner_model_a/b/tie).
Làm baseline nhanh: TfidfVectorizer + LogisticRegression.
Nâng cấp bằng cách fine-tune một model nhỏ dạng BERT/DeBERTa để phân loại 3 lớp (A thắng / B thắng / Hòa).



Tiêu chí nghiệm thu: Nộp bài dự đoán hợp lệ trên Kaggle; đạt log-loss thấp hơn baseline TF-IDF; viết notebook giải thích rõ bước EDA, feature engineering và lý do chọn model.
📚 Link cuộc thi: https://www.kaggle.com/competitions/llm-classification-finetuning



✅ Bài 5 — 🛡️ Kaggle: AI Agent Security — Multi-Step Tool Attacks


Vì sao hot 2026: Khi Agent được cấp quyền gọi tool thật (đọc file, gọi API, thao tác trình duyệt...), bảo mật Agent trở thành mảng nóng nhất trong AI Safety. Cuộc thi này được đồng tổ chức bởi OpenAI, Google và IEEE.
Yêu cầu / Cách làm chi tiết:

Đọc kỹ mô tả benchmark: bạn cần viết thuật toán tấn công để phát hiện các lỗi có thể tái lập (reproducible failures) khi một Agent dùng nhiều bước gọi tool liên tiếp.
Chạy notebook mẫu (Getting Started Notebook) trong phần Code của cuộc thi để hiểu cấu trúc SDK đánh giá (aicomp_sdk, kaggle_evaluation).
Thử nghiệm các kịch bản tấn công multi-step (ví dụ: chèn chỉ dẫn ẩn giữa các bước để đánh lừa Agent thực hiện hành động ngoài ý muốn) trong môi trường offline xác định (deterministic).



Tiêu chí nghiệm thu: Notebook submit chạy được trong sandbox của Kaggle không lỗi; hiểu và giải thích được ít nhất 2 kiểu lỗi "multi-step tool attack" khác nhau mà thuật toán của bạn phát hiện ra.
📚 Link cuộc thi: https://www.kaggle.com/competitions/ai-agent-security-multi-step-tool-attacks



✅ Bài 6 — 🧩 ARC Prize 2026 — thử sức với Reasoning Model


Vì sao hot 2026: ARC-AGI là benchmark đo khả năng suy luận tổng quát thật sự (giải bài toán chưa từng gặp) thay vì chỉ ghi nhớ mẫu — đúng tinh thần của làn sóng "reasoning model" (o1, DeepSeek-R1, RLVR) đã định hình nửa đầu 2026.
Yêu cầu / Cách làm chi tiết:

Xem các ví dụ task: mỗi task là một phép biến đổi lưới ảnh (grid transformation) có vài ví dụ input→output, bạn phải suy ra quy luật rồi áp dụng cho input mới.
Cách tiếp cận cho người mới: viết một bộ rule-based/DSL (domain-specific language) đơn giản để thử khớp các phép biến đổi phổ biến (xoay, lật, tô màu, đối xứng...).
Cách tiếp cận nâng cao: thử fine-tune một model nhỏ theo hướng RLVR (Reinforcement Learning with Verifiable Rewards) — model tự sinh lời giải, được "thưởng" nếu đúng đáp án kiểm chứng được.



Tiêu chí nghiệm thu: File submission đúng định dạng JSON theo yêu cầu (attempt_1, attempt_2 cho mỗi task); giải đúng được ít nhất vài task trong bộ ví dụ công khai.
📚 Link cuộc thi: https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2



✅ Bài 7 — 🧠 Multi-Agent System thực chiến — "Research Agent" nội bộ (Project tổng hợp)


Vì sao hot 2026: Xu hướng sản xuất (production) năm 2026 không còn là 1 Agent làm mọi việc, mà là nhiều Agent chuyên biệt phối hợp dưới 1 Agent quản lý (Manager) — mỗi Agent giỏi một việc, dễ kiểm soát và debug hơn hẳn 1 Agent ôm đồm.
Yêu cầu / Cách làm chi tiết:

Thiết kế một hệ gồm: 1 Manager Agent + tối thiểu 2 Worker Agent chuyên biệt — ví dụ: 1 agent tìm kiếm web, 1 agent tóm tắt nội dung, 1 agent viết báo cáo markdown cuối cùng.
Dùng smolagents (tiếp nối Bài 1) hoặc LangGraph để orchestrate — Manager nhận yêu cầu, tự chia việc cho từng Worker, tổng hợp kết quả.
Thêm cơ chế memory để Agent nhớ ngữ cảnh giữa các câu hỏi liên tiếp, và validation để kiểm tra output cuối trước khi trả về người dùng.
Chủ đề gợi ý để bám sát TNU Hub: "Research Agent" tự tìm và tổng hợp các thông báo mới nhất từ cổng ICTU, phân loại theo mức độ quan trọng, rồi viết báo cáo tóm tắt hàng tuần.



Tiêu chí nghiệm thu: Hệ thống chạy từ đầu đến cuối không cần can thiệp tay; log lại được reasoning trace của từng Agent (ai làm gì, khi nào); output cuối cùng là 1 báo cáo có cấu trúc rõ ràng, có trích nguồn thông tin đã dùng.
📚 Link học:

Miễn phí — học tiếp Unit 2–3 của khóa ở Bài 1: https://huggingface.co/learn/agents-course/en/unit1/introduction
Có phí, đi sâu hơn về multi-agent orchestration bằng smolagents: https://www.datacamp.com/courses/ai-agents-with-hugging-face-smolagents