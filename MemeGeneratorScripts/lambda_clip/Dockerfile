# Lambda container: ffmpeg (static build with libx264 and drawtext) plus the caption renderer
FROM public.ecr.aws/lambda/python:3.12

RUN dnf install -y xz tar bzip2 \
 && curl -fsSL https://johnvansickle.com/ffmpeg/releases/ffmpeg-release-amd64-static.tar.xz -o /tmp/ff.tar.xz \
 && mkdir /tmp/ff && tar -xJf /tmp/ff.tar.xz -C /tmp/ff --strip-components=1 \
 && mv /tmp/ff/ffmpeg /tmp/ff/ffprobe /usr/local/bin/ && rm -rf /tmp/ff /tmp/ff.tar.xz \
 && curl -fsSL https://github.com/dejavu-fonts/dejavu-fonts/releases/download/version_2_37/dejavu-fonts-ttf-2.37.tar.bz2 -o /tmp/dejavu.tar.bz2 \
 && tar -xjf /tmp/dejavu.tar.bz2 -C /tmp \
 && cp /tmp/dejavu-fonts-ttf-2.37/ttf/DejaVuSans-Bold.ttf /var/task/font.ttf \
 && rm -rf /tmp/dejavu*

RUN pip install --no-cache-dir boto3 pillow

COPY handler.py ${LAMBDA_TASK_ROOT}/
CMD ["handler.handler"]
