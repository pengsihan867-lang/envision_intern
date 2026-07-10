FROM harbor.eniot.io/envisioniot/python3:latest

LABEL MAINTAINER="<feng.xiong@envision-digital.com>"

RUN mkdir -p /shandong_monthahead_supply_demand

ADD . /shandong_monthahead_supply_demand/

WORKDIR /shandong_monthahead_supply_demand

RUN ln -sf /usr/share/zoneinfo/Asia/Shanghai /etc/localtime && echo "Asia/Shanghai" > /etc/timezone

# 指定pip源
RUN pip install --upgrade pip
RUN pip config set global.index-url https://pypi.mirrors.ustc.edu.cn/simple/

RUN pip install flask==2.0.1
RUN pip install flask_apscheduler==1.12.2
RUN pip install apscheduler==3.7.0
RUN pip install loguru==0.5.3
RUN pip install pandas==1.2.4
RUN pip install numpy
RUN pip install pymysql==1.0.2
RUN pip install DBUtils==2.0.2
RUN pip install scikit_learn==1.0.2
RUN pip install -U chinesecalendar
RUN pip install joblib==1.1.0
RUN pip install bayesian_optimization==1.2.0
RUN pip install python_dateutil==2.8.2
RUN pip install xgboost==1.6.0
RUN pip install enos-poseidon==0.1.8

ENTRYPOINT ["sh", "-c", "pip install chinesecalendar -U -i https://pypi.tuna.tsinghua.edu.cn/simple && exec && exec python api_service.py"]